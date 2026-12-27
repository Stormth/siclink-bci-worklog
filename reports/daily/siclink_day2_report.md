# SiClink Day-2 report — KRR encoding-model baseline

Date: 2026-12-18 (node03). All new code is in
`/work/2026/guotianhang/siclink/siclink_lab`; `data/` and `baseline/` were not
modified. Nothing was uploaded.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Six-window counts + separate cache | `counts6.py` | Edges `[40, 60, 80, 100, 130, 170, 250]` ms (6 windows), raw `float32` per-trial counts, cache under `cache/counts6/`; Day-1 5×42 ms cache under `cache/counts/` untouched. |
| Glyph features + KRR + likelihood | `krr.py` | 1,088-dim glyph features (4×4 + 8×8 pooled grayscale pixels and oriented 2nd-derivative energies σ∈{1,2,4}, θ∈{0°,45°,90°,135°}, 8×8-pooled × σ⁴); train-only standardisation; RBF KRR on median-squared-distance length scale; 5-fold character-CV reliability weights; gain-invariant weighted Poisson/multinomial `LL`; row z-score; argmax + Hungarian; official OCF via existing wrapper. |
| Proxy CV CLI | `scripts/run_krr_cv.py` | Runs T1/T2/T3 using existing split manifests; writes JSON. |
| Tests | `tests/test_krr.py` | Added 11 tests (shape/finite features, reference equivalence, kernel symmetry/PSD-ish, KRR finite, no-leak target/exclusion checks, likelihood shape/finite/gain scaling, Hungarian permutation/optimality, 6-window boundaries). Prior 15 tests still pass → **26 total**. |
| Results | `reports/cv_krr.json`, `reports/run_krr_cv.log`, `reports/run_tests_day2.log`, `reports/DAY2.md` | Exact measured outputs below. |

Reference text read: `references/public_nb41_krr.txt` (237 lines). Only the KRR
glyph encoder, Poisson likelihood, and Hungarian decoding were implemented; no
contrastive decoder, neural CNN, TTA, T1 transductive refinement, or font
candidate rendering.

## Commands run and actual results

Python: `/home/2026/guotianhang/venvs/RL/bin/python`. `nvidia-smi` showed
GPUs 0–3 busy and GPU 4 idle, so scoring used `CUDA_VISIBLE_DEVICES=4` with
`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`; all KRR linear algebra was CPU.

### 1. Byte counts / feature sanity

- 6-window counts built lazily on first use for the 8 training blocks only
  (`cache/counts6/` **226 MB**; old `cache/counts/` remains **393 MB**).
  Train counts shapes: `(10992, 134, 6)` for mice1 and `(10992, 78, 6)` for
  mice2, dtype `float32`.
- Vectorised glyph features matched a direct scalar reimplementation of the
  reference on 4 pictures with max abs diff **7.45e-9**; shape `(2748, 1088)`,
  all finite.
- Median squared feature distance: full 2,748-glyph standardisation
  **1936.8430**; T1 2,408-train-glyph standardisation **1938.9265**.

### 2. Unit tests

```bash
cd /work/2026/guotianhang/siclink
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4 \
  /home/2026/guotianhang/venvs/RL/bin/python \
  -m unittest discover -s siclink_lab/tests -t . -v \
  2>&1 | tee siclink_lab/reports/run_tests_day2.log
```

Result: **26 tests passed** (`Ran 26 tests in 10.175s`), including all 15
Day-1 tests. New tests cover feature shape/finite, vectorised-vs-scalar
feature equivalence, kernel symmetry/PSD-ish eigen sanity, KRR prediction
finite/positive, train-only standardisation, T1 held-out exclusion, T3
train/validation row disjointness and invariance to validation-row edits,
likelihood shape/finite/gain scaling, row z-score, and Hungarian permutation /
brute-force optimality.

### 3. KRR proxy CV

```bash
cd /work/2026/guotianhang/siclink
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4 \
  /home/2026/guotianhang/venvs/RL/bin/python \
  -m siclink_lab.scripts.run_krr_cv --device cuda:0 --batch-size 256 \
  --out siclink_lab/reports/cv_krr.json 2>&1 | tee siclink_lab/reports/run_krr_cv.log
```

Saved: `reports/cv_krr.json`, log `reports/run_krr_cv.log`. Total runtime
**251.3 s** (first run included building `counts6` cache):
setup **8.6 s**, 6-window count loading/counting **8.5 s**, features + distance
matrices **10.7 s**, task timings: T1 mice1 9.8 s, mice2 11.3 s; T2 mice1
17.1 s, mice2 15.8 s; T3 mice1 103.3 s, mice2 74.9 s (OCF scoring of 8 large
T3 blocks dominates; all linear algebra CPU).

### Combined proxy OCF results

Official OCF means on crisp predicted glyphs (`image >= 128`), pooling all
blocks per (task, mouse). **Hungarian** is the primary decoder as in the
reference; argmax is shown for comparison.

| Task | Mouse | Day-1 template (Hungarian) | **Day-2 KRR Hungarian** | Day-2 KRR argmax | KRR Hungarian − template |
|---|---:|---:|---:|---:|---:|
| T1 (zero-shot, 340 heldout) | mice1 | N/A | **96.9138** | 89.8664 | N/A |
| T1 (zero-shot, 340 heldout) | mice2 | N/A | **77.4849** | 68.0976 | N/A |
| T2 (cross-day, session4) | mice1 | 20.9791 | **34.5649** | 33.8613 | +13.5858 |
| T2 (cross-day, session4) | mice2 | 16.9961 | **23.9072** | 24.4431 | +6.9111 |
| T3 (single-trial, seen) | mice1 | 14.2708 | **19.3468** | 19.3434 | +5.0760 |
| T3 (single-trial, seen) | mice2 | 13.4339 | **16.6099** | 16.5853 | +3.1760 |
| **Equal-weight 3-task mean** | | **N/A** (T2+T3 only: 16.4200) | **44.8046** | 42.0329 | — |

Task means (average of mice1/mice2):

| Decoding | T1 | T2 | T3 | Equal-weight 3-task mean | T2+T3 mean |
|---|---:|---:|---:|---:|---:|
| KRR Hungarian | 87.1994 | 29.2361 | 17.9783 | **44.8046** | 23.6072 |
| KRR argmax | 78.9820 | 29.1522 | 17.9644 | 42.0329 | 23.5583 |
| Day-1 template Hungarian | N/A | 18.9876 | 13.8524 | null (helper reports missing T1) | 16.4200 |

Exact-picture top-1 accuracy (Hungarian): T1 mice1 0.9588 (326/340), mice2
0.7294 (248/340); T2 mice1 0.1838 (505/2748), mice2 0.0750 (206/2748); T3
mice1 0.0354 (389/10992), mice2 0.0154 (169/10992). Hungarian always produced
unique predictions (340/340 or 2748/2748 per block); argmax collided heavily
(e.g. 1,237–1,614 unique of 2,748).

T3 per-session Hungarian OCF (mice1 / mice2): session1 18.4159 / 16.6441,
session2 20.5003 / 16.2499, session3 18.9901 / 16.9428, session4 19.4811 /
16.6026.

## Choices and edge cases (verified against files)

- **6-window counts**: `[40, 60, 80, 100, 130, 170, 250]` ms, half-open
  windows; spikes `<40` or `>=250` ms excluded. Reference equivalence verified
  at window boundaries. Old 5-bin cache/module untouched; `counts6.py` is a
  separate module and cache namespace. Only the 8 training blocks were needed
  for proxy tasks, so only they were cached; generic loaders for test blocks
  exist and build lazily if called.
- **Glyph features**: computed from the training pictures as grayscale
  `uint8 / 255`, matching the reference (`pics.astype(np.float32)/255`), not
  from crisp masks. Output glyphs for OCF are always crisp binarised pictures.
  Feature standardisation mean/std uses only the active training glyphs:
  all 2,748 pictures for T2/T3, and the 2,408 non-heldout pictures for T1
  (no heldout mean/std/median/CV leakage).
- **KRR**: RBF kernel `exp(-gs/med * D2)` on squared Euclidean feature
  distance; `med` = median of the first 300×300 training-glyph `D2` block
  (matching the reference), computed separately for T1 and seen tasks.
  Predictions are `exp(Ks @ A + mean)` with target `log(Y + 0.05)` and
  `(K + lam I)A = Yt - mean`. Kernel/solve use float64 after float32 feature
  distances; `D2` is symmetrised and clipped ≥0. Parameters exactly:
  mice1 `gs=0.5, lam=1.0, p=0.5`; mice2 `gs=0.25, lam=1.0, p=1.0`.
- **Reliability weights**: 5-fold CV over training characters only, fold =
  `arange(n_train) % 5`; per output dimension Pearson correlation of
  `log(pred+0.05)` vs `log(truth+0.05)` after centering, clipped ≥0, raised
  to `p`. T1 uses the 2,408 training characters and their 4-repeat targets
  only; T2 uses sessions 1–3 targets only; T3 uses the 8,244 `train_rows`
  targets only (validation rows never enter targets or CV).
- **T1 proxy (zero-shot)**: training glyph set = the 2,408 pictures outside
  `heldout_pictures`; per-session target = mean of the 4 training repeats per
  training picture; joint `4×U×6` target. Predict the 340 heldout pictures
  from their glyph features (candidate set = heldout pictures). Evaluation
  pseudo-samples are the 340 heldout pictures; for each session, counts are
  the sum of its 4 held-out training repeats (pooled counts). Score matrix =
  **sum over the 4 sessions of `LL(x_s, pred[:, s], weights[s])`**, where each
  session has its own gain-invariant likelihood term and per-session CV
  weights (allows per-session gain differences); then row z-score and
  Hungarian. This is the most important new number: zero-shot proxy works.
- **T2 proxy (cross-day)**: joint KRR trained only on sessions 1–3
  (`3×U×6` targets from 4-repeat means), in-sample predictions `PS` for the
  2,748 training glyphs. New-day handling follows the reference task-2 code:
  average predicted responses over sessions 1–3 (`PS.mean(1)`), then rescale
  each output dimension by the unlabeled session-4 mean per-trial count
  divided by the predicted mean (`xs` = sum of the 4 validation repeats per
  picture; `mu *= (xs.mean(0)/4) / mu.mean(0)`); weights are the session-1–3
  CV weights averaged over sessions. **No session-4 labels are used in
  fitting/CV**; session-4 counts are used only for this unsupervised gain
  calibration. Observed gain median 1.21 (mice1) / 1.07 (mice2), with rare
  near-zero-prediction outputs producing large ratios (max 3.82 / 341.07;
  recorded in JSON).
- **T3 proxy (single trial, seen)**: joint 4-session KRR (`4×U×6`), per-session
  target = mean over only that session's 3 `train_rows` repeats per picture.
  Predictions `PS[:, s]` and per-session CV weights score the single
  held-out validation row per picture via `LL(X_val, PS[:, s], weights[s])`
  (no contrastive blend); row z-score then Hungarian per (mouse, session)
  block; per-mouse OCF pools all 4 sessions.
- **Decoding**: score matrices are row-z-scored with `std + 1e-9`; Hungarian
  uses `scipy.optimize.linear_sum_assignment(-scores)` on square 340×340 or
  2748×2748 blocks, always yielding a permutation. OCF uses the existing
  `score_crisp_indices` wrapper around the official scorer.

## Limitations

- These are proxy splits built from training blocks, not the real test set:
  T1 candidates are the 340 held-out training pictures (not rendered font
  glyphs), and T1 pseudo-samples pool the 4 training repeats per session
  rather than 20 real test trials. T2 trains on 3 sessions (proxy) rather
  than 4 and validation is session 4 rather than session 5. T3 targets use
  3 training repeats per picture/session rather than 4.
- T2 uses unsupervised session-4 count mean for per-dimension gain
  calibration (matching the reference's task-2 logic); it uses no labels but
  is transductive over the validation counts.
- Only the KRR encoding model is implemented; no contrastive decoder/neural
  CNN/TTA/T1 transductive refinement/font rendering, no test-set predictions,
  and no upload.
