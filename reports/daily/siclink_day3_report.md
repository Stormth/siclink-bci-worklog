# SiClink Day-3 report — 5×42 ms CNN glyph→response encoder (first pilot)

Date: 2026-12-19 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified. Nothing was uploaded.

Reference text read: `references/full_disclosure_59.txt` (encoder, features,
likelihood, and "what did not work" sections) and the existing Day-2 KRR code.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| CNN encoder + training | `cnn.py` | One encoder per mouse, 64×64 grayscale/255 input; conv 9×9 → 7×7 → avgpool → 5×5 → 5×5 → avgpool to 64 channels at **16×16** (BN + ELU after each conv), then **2** residual 3×3 blocks. Feature map verified `(B, 64, 16, 16)`. |
| Readout | `cnn.py` | Rank-3 shared channel weights `C (64×3)`, shared temporal basis `T (5×3)`, per-unit spatial mask `M (U×3×16×16)`; per-session deltas `dC/dM` (L2-pulled to shared with weight 3); per-session per-unit-bin gain/bias. Prediction formula exactly as documented in `cnn.py` docstring. |
| Targets / whitening | `cnn.py` | Raw 5×42 ms counts → Anscombe `sqrt(c+3/8)` → per-session per-unit-bin z-score (training rows only); full `(U*5)×(U*5)` trial-noise covariance `S` from same-character training-repeat residuals; `Σ_a = 0.4 S + 0.6 diag(S)`; symmetric eigen whitening `W = Σ_a^{-1/2}` (eigenvalue floor `1e-8 * max`). |
| Optimisation | `cnn.py` | AdamW lr 3e-3, weight decay 1e-4, one-cycle (`pct_start=0.3`, `div_factor=25`, `final_div_factor=1e4`), batch 64 characters with one random training trial per (character, session) per step, random ±1 px shift augmentation (zero-padded), 90 epochs (reference proxy-model length; brief allows <120 for pilot). L1 1e-3 on masks (mean-reduced, see choice below), weight-3 L2 pull on session deltas. |
| Evaluation / CLI | `scripts/run_cnn_cv.py` | T1/T2/T3 proxy cells using existing split manifests, checkpoint save/load (`runs/`, git-ignored), optional 9-shift TTA, JSON merge. Reuses `krr.poisson_ll`, row z-score, Hungarian, official OCF. |
| Tests | `tests/test_cnn.py` | Added 11 tests: default forward shape/finite (16×16, 64 ch), averaged-readout shape, shift augmentation, deterministic init, deterministic short training, target transform/z-score, whitening symmetry/`WΣW=I`, inverse Anscombe positivity, readout→likelihood shape/finite, no-leak row selection for T1/T2/T3 (validation-row corruption does not affect training targets), deterministic TTA. Prior 26 tests pass → **37 total**. |
| Results / logs | `reports/cv_cnn.json`, `reports/cv_cnn_tta.json`, `reports/run_cnn_*.log`, `reports/run_tests_day3.log`, `reports/DAY3.md` | Exact measured outputs below. Checkpoints are in `runs/` (not committed). |

## Commands run and actual results

Python: `/home/2026/guotianhang/venvs/RL/bin/python` (torch 2.14.0+cu130).
`nvidia-smi` showed GPUs 0–1 occupied by others and GPUs 2–7 idle; training used
GPUs 2–7 with `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4`. No other users'
processes were touched.

### 1. Unit tests

```bash
cd /work/2026/guotianhang/siclink
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  /home/2026/guotianhang/venvs/RL/bin/python \
  -m unittest discover -s siclink_lab/tests -t . -v \
  2>&1 | tee siclink_lab/reports/run_tests_day3.log
```

Result: **37 tests passed** (`Ran 37 tests in 6.536s`), including all 26
Day-1/2 tests and the 11 new CNN tests.

### 2. Smoke pilot (10 epochs, T3 mice1)

First checked forward/backward on GPU (batch-64 step ~20 ms) and a 16-picture
single-session overfit run (whitened MSE 0.416 → 0.128 in 60 epochs, 4.5 s),
confirming the model can fit data. Then ran a short pilot:

```bash
mkdir -p siclink_lab/runs
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  /home/2026/guotianhang/venvs/RL/bin/python \
  -m siclink_lab.scripts.run_cnn_cv --device cuda:0 \
  --tasks task3 --mice mice1 --epochs 10 --seed 0 \
  --out siclink_lab/runs/pilot_t3_mice1.json --run-dir siclink_lab/runs
```

Pilot result: train 15.9 s, total 61.2 s; T3 mice1 Hungarian OCF **17.9559**
(argmax 18.0859), top-1 0.0243 (Hungarian). This confirmed the pipeline and
that the loss was finite/decreasing before scaling to 90 epochs.

### 3. Full 90-epoch proxy runs (single seed 0, six cells)

Each cell was run with the same CLI, one process per cell, e.g.:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  /home/2026/guotianhang/venvs/RL/bin/python \
  -m siclink_lab.scripts.run_cnn_cv --device cuda:0 \
  --tasks task3 --mice mice1 --epochs 90 --seed 0 \
  --out siclink_lab/runs/cell_task3_mice1.json --run-dir siclink_lab/runs
```

T3 mice1/mice2 were run concurrently on GPUs 2/3; T2 and T1 mice1/mice2 were
run concurrently on GPUs 4–7. Logs are `reports/run_cnn_t3_mice1.log`,
`run_cnn_t3_mice2.log`, `run_cnn_t2_mice1.log`, `run_cnn_t2_mice2.log`,
`run_cnn_t1_mice1.log`, `run_cnn_t1_mice2.log`. The six JSON cells were merged:

```bash
/home/2026/guotianhang/venvs/RL/bin/python -m siclink_lab.scripts.run_cnn_cv \
  --merge siclink_lab/runs/cell_task1_mice1.json \
          siclink_lab/runs/cell_task1_mice2.json \
          siclink_lab/runs/cell_task2_mice1.json \
          siclink_lab/runs/cell_task2_mice2.json \
          siclink_lab/runs/cell_task3_mice1.json \
          siclink_lab/runs/cell_task3_mice2.json \
  --out siclink_lab/reports/cv_cnn.json
```

Per-cell training time (GPU, 90 epochs, ~43 steps/epoch) was **106.4–121.1 s**;
per-cell total task timing including prep/eval/OCF was **110.6–165.7 s**
(T1 m1 116.0 s, m2 110.6 s; T2 m1 126.0 s, m2 124.0 s; T3 m1 165.7 s,
m2 164.0 s; summed sequential 809.3 s; actual parallel wall ~3 min for T3 and
~2 min for the four T2/T1 cells).

Final whitened training MSE (mean over batch/sessions/dims) ranged
0.9043–0.9259; target whitened variance is around 0.91–0.95. Training loss
plateaued around epoch 40–60, with the one-cycle decay to ~1e-8 at epoch 90.

### Completed proxy OCF results (official scorer, crisp predicted glyphs)

Hungarian decoding (primary; argmax shown below). All numbers are official
mean OCF over pooled blocks per (task, mouse). Day-2 KRR reference numbers are
from `reports/cv_krr.json`.

| Task | Mouse | Day-2 KRR Hung. | **Day-3 CNN Hung.** | CNN − KRR | CNN top-1 acc. |
|---|---|---:|---:|---:|---:|
| T1 zero-shot (340) | mice1 | 96.9138 | **96.8839** | −0.0299 | 0.9618 (327/340) |
| T1 zero-shot (340) | mice2 | 77.4849 | **75.0574** | −2.4275 | 0.6941 (236/340) |
| T2 cross-day (s4) | mice1 | 34.5649 | **32.8368** | −1.7281 | 0.1630 (448/2748) |
| T2 cross-day (s4) | mice2 | 23.9072 | **20.0136** | −3.8936 | 0.0400 (110/2748) |
| T3 single-trial | mice1 | 19.3468 | **18.8699** | −0.4769 | 0.0348 (383/10992) |
| T3 single-trial | mice2 | 16.6099 | **16.6790** | **+0.0691** | 0.0162 (178/10992) |

Task means (average of mice1/mice2) and equal-weight 3-task mean:

| Decoding | T1 | T2 | T3 | **Equal-weight 3-task mean** |
|---|---:|---:|---:|---:|
| Day-2 KRR Hungarian | 87.1994 | 29.2361 | 17.9783 | **44.8046** |
| Day-3 CNN Hungarian | 85.9707 | 26.4252 | 17.7744 | **43.3901** |
| Day-3 CNN + 9-shift TTA Hungarian | 86.7330 | 27.0384 | 17.8935 | **43.8883** |
| Day-2 KRR argmax | 78.9820 | 29.1522 | 17.9644 | 42.0329 |
| Day-3 CNN argmax | 75.4139 | 26.9029 | 18.0263 | 40.1144 |
| Day-3 CNN + TTA argmax | 77.1097 | 26.9826 | 18.0589 | 40.7171 |

**Verdict:** the CNN did **not** improve on the Day-2 KRR overall. Overall
proxy OCF dropped from 44.8046 (KRR) to **43.3901** (CNN, −1.4145), or
**43.8883** with TTA (−0.9163). It was essentially tied on T1 mice1 (−0.03) and
slightly better on T3 mice2 (+0.07); it was worse on the other four cells,
most notably T2 mice2 (−3.89) and T1 mice2 (−2.43). This is an honest negative
result for the first single-seed 90-epoch pilot.

T3 per-session Hungarian OCF (CNN / KRR when available from Day 2):
- mice1: s1 17.3217, s2 21.2827, s3 17.3495, s4 19.5259 (CNN)
- mice2: s1 17.0491, s2 16.1672, s3 17.1299, s4 16.3696 (CNN)

T3 model details: reliability weights mean 0.427–0.479, all finite, and
`mu_min` = 1e-3 after inverse-Anscombe clipping (some low predictions hit the
floor). T1 weights mean ~0.458 (mice1) / 0.474 (mice2). T2 weights mean ~0.458 /
0.485. Hungarian always produced unique predictions (340/340 or 2748/2748);
argmax collided substantially (e.g., 1,150–1,632 unique of 2,748).

### 4. Optional 9-shift TTA (reported separately)

Loaded the six saved 90-epoch checkpoints and averaged encoder predictions over
the 9 ±1-px glyph shifts before inverse Anscombe/likelihood (reliability weights
recomputed from TTA predictions). Log:
`reports/run_cnn_tta.log`; merged JSON: `reports/cv_cnn_tta.json`.

| Cell | CNN no TTA Hung. | CNN + TTA Hung. | TTA Δ |
|---|---:|---:|---:|
| T1 mice1 | 96.8839 | 96.9304 | +0.0465 |
| T1 mice2 | 75.0574 | 76.5355 | +1.4781 |
| T2 mice1 | 32.8368 | 33.6553 | +0.8185 |
| T2 mice2 | 20.0136 | 20.4214 | +0.4078 |
| T3 mice1 | 18.8699 | 19.0090 | +0.1391 |
| T3 mice2 | 16.6790 | 16.7780 | +0.0990 |
| **3-task mean** | **43.3901** | **43.8883** | **+0.4982** |

TTA helped every cell (largest on T1/T2 mice2), but still left the CNN below
KRR overall. TTA evaluation took 132.2 s total sequentially (T1 7.4/5.6 s,
T2 18.2/16.1 s, T3 41.3/40.9 s including OCF scoring).

## Choices, simplifications and edge cases (documented)

- **Architecture**: the reference gives the kernel/stride sequence but not
  intermediate channel counts. Used channels `[32, 32, 64, 64]` (9×9 and 7×7
  convs at 32 channels, two 5×5 convs at 64 channels, final features 64×16×16),
  stride 1 with same padding, avg-pool 2 after 7×7 and after the second 5×5
  conv, then 2 residual blocks (`3×3-BN-ELU-3×3-BN` + skip + ELU). Verified
  feature map shape `(B, 64, 16, 16)` in tests.
- **Readout**: `pred_s[u,t] = gain_s[u,t] * Σ_r T[t,r] Σ_{h,w} M_s[u,r,h,w]
  Σ_c C_s[c,r] F[c,h,w] + bias_s[u,t]`, with `C_s = C + dC_s`,
  `M_s = M + dM_s`; gain/bias are per-session per-unit per-bin
  (`(S,U,5)`), `C` shared `(64,3)`, `T` shared `(5,3)`, `M` shared
  `(U,3,16,16)`. Deltas are zero-initialised; gain initialised to 1, bias 0.
- **Session pull / L1**: pull penalty is `3.0 * Σ_s (||dC_s||_2^2 + ||dM_s||_2^2)`
  (sum of squares, literal weight 3). L1 mask penalty is
  `1e-3 * (mean|M| + mean|dM|)` — **mean-reduced** rather than summed: an
  initial 3-epoch smoke test with summed L1 (`1e-3 * sum`) combined with Adam
  collapsed the masks to ~0 within 3 epochs (L1 term 0.88 → 0.017 and MSE did
  not learn), so the mean-reduced form was used and documented here.
- **Targets / whitening**: Anscombe `sqrt(c+3/8)` then per-session per-unit-bin
  z-score from training rows only (T3: 8,244 `train_rows`; T2: sessions 1–3 all
  rows; T1: 2,408 non-heldout pictures' rows). `S` uses residuals between
  same-picture repeats with denominator `n_pictures*(n_repeats-1)`; full
  covariance fits cheaply (670×670 max), eigen-decomposition of
  `Σ_a = 0.4 S + 0.6 diag(S)` with eigenvalues clipped at `1e-8 * max`
  (observed covariance eig ranges ~0.58–10.39). No fallback needed.
- **Training**: one random training trial per (picture, session) per step,
  batch of 64 shuffled training pictures (last partial batch included);
  ±1 px per-sample zero-padded random shifts; 90 epochs single seed 0; no
  ensemble. Loss is mean whitened MSE over batch/sessions/dims plus penalties.
- **Likelihood and weights**: reused `krr.poisson_ll` and Hungarian/row-z-score.
  The CNN predicts z-scored Anscombe means; predictions are mapped back to
  positive per-trial counts by `max((z*std + mean)^2 - 3/8, 1e-3)` (inverse
  Anscombe, clipped from below). Likelihood uses raw observed counts as `x` and
  predicted mean counts as `mu`, matching the KRR setup. Reliability weights
  are a simpler calibrated score than KRR's 5-fold CV weights: per output
  dimension, in-sample Pearson correlation between encoder predicted z and mean
  training-target z on training pictures only, clipped ≥0, raised to power 0.5.
  No validation labels enter weights.
- **T3 proxy**: four session slots trained on 8,244 `train_rows` per session
  (3 repeats/picture); evaluation uses the single heldout validation row per
  picture (`x` raw counts), per-session `LL(x_val, mu[:,s], weights[s])`, then
  row z-score + Hungarian per block; per-mouse OCF pools all 4 sessions.
- **T2 proxy (cross-day)**: trained only on sessions 1–3 (3 slots, all 4
  repeats/picture); **no session-4 labels** used. For session4 prediction:
  average the trained session slots' `C_s`, `M_s`, gain, bias (and training
  session z mean/std) into one averaged readout, map to counts, then apply the
  KRR-style unsupervised per-output gain rescale
  `mu *= (xs.mean(0)/4) / mu_raw.mean(0)` where `xs` are session4 4-repeat
  summed validation counts. Weights are averaged over sessions 1–3. Observed
  gain min/median/max: mice1 0.250 / 1.476 / 4.375; mice2 0.123 / 1.138 /
  1602.65 (rare near-zero predicted mean denominator, same instability noted
  for KRR).
- **T1 proxy (zero-shot)**: retrained excluding the 340 heldout pictures from
  all training pictures, target stats, whitening covariance, and reliability
  weights; predicts the 340 heldout glyphs. Score = sum over 4 sessions of
  per-session `LL(eval_counts[s], mu_held[:,s], weights[s])` on the 340
  pseudo-samples pooling 4 repeats per session (same structure as Day 2 / KRR),
  then row z-score + Hungarian.
- **TTA**: optional `--tta-radius 1` averages the encoder predictions over the
  9 shifts before inverse Anscombe and scoring; reported separately and not
  mixed into the primary no-TTA result.
- **Prediction-to-count floor**: inverse Anscombe can be negative for small
  predicted Anscombe values; clipped at 1e-3 to keep `mu > 0` for Poisson LL
  (T3 `mu_min` = 0.001 exactly on some dims).

## Limitations

- Single seed (seed 0), single model per cell; no ensemble/seed averaging,
  no fine-tuning, no task-1 transductive training rows.
- 90 epochs (reference proxy-model length) rather than 120; architecture
  channel widths and mean-reduced L1 are documented simplifications.
- Explanatory power of the first pilot is modest: training-picture Pearson
  correlations averaged ~0.20–0.23 in z-space (whitened R² ~5–6%), consistent
  with training whitened MSE plateauing near 0.90–0.93. The Day-2 KRR baseline
  remains better overall on the proxy tasks.
- Likelihood is the simple gain-invariant weighted Poisson likelihood with
  in-sample reliability weights; the 59.31 write-up's calibrated error-aware
  full-covariance Gaussian likelihood, Sinkhorn, MBR, empirical-Bayes
  templates, gray expected-OCF outputs, and exact font canvas/shift handling
  were **not** implemented.
- Proxy splits are synthetic training-block splits (same as Days 1–2), not
  the real test set; T2 uses unsupervised session-4 mean gain rescaling over
  validation counts (no labels). No test-set predictions, submission package,
  or upload was produced.
