# SiClink Day-9 report — mixed-decoder bookkeeping + T2 label-free glyph-shift search

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified and nothing was uploaded. No CNN or
KRR encoder was retrained: all numbers reuse existing Day-6/8 checkpoints, KRR
stores and saved report JSONs. New result JSONs/logs live under `reports/`
(and `reports/day9_logs/`); selected-shift `mu` arrays were saved under
`runs/t2_shift/` (git-ignored).

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Mixed-decoder summary | `mixed_decoder.py`, `scripts/run_mixed_decoder_summary.py` | Pure combine/summarize/enumerate layer for per-task decoder choices (Hungarian vs pure MBR / Sinkhorn MAP) from saved cells; reproduces uniform-Hungarian 51.5534 and per-task best mix 51.8636; scans all `reports/mbr_*.json` variants and reports per-cell oracle plus fusion-alpha/model-mismatch sensitivity mixes. Decoder per task is chosen by labelled-proxy CV; no retraining. |
| Label-free shift search | `t2_shift.py`, `scripts/run_t2_shift_search.py` | Exact zero-filled integer glyph shifts matching `cnn.shift_batch`; raw-shift predictions from the existing T2 seed-0/1/2 checkpoints with TTA-neighbourhood averaging; label-free marginal log-likelihood criterion on the frozen Day-6 calibrated Gaussian likelihood; per-shift official OCF as optimistic diagnostic only; baseline gates, selected-shift re-calibrated standalone/fused evaluation, α grid, optional shifted KRR recompute, T2 MBR re-check, selected-`mu` artifact save. |
| Tests | `tests/test_day9.py` | 12 new tests (95 total after Day 9): shift-array identity/formula vs `cnn.shift_batch` for small and large shifts; TTA-average-from-raw-grid equivalence to direct shifted-TTA predictions; marginal-log-likelihood known values and invariance; selection ignores OCF diagnostics; criterion unaffected by corrupted `true_cols`/labels; cached frozen calibration reproduces stored Day-6 T2 scores (`max_abs_diff 0.0`); cached KRR shift-0 reproduces stored KRR T2 scores (`max_abs_diff 0.0`); mixed-decoder combine/best-per-task/uniform/oracle; cached mixed-decoder CLI reproduction (51.5534/51.8636); cached shift-report selection/baseline-gate check. |

### Shift-search criterion and no-label statement

- **Primary label-free criterion:** for each candidate shift `(di, dj)`, form
  the calibrated CNN Gaussian log-likelihood matrix `L[r, c]` (rows = observed
  session-4 proxy responses `y_r`, columns = candidate glyphs shifted by
  `(di, dj)`, TTA radius 1 averaged over the 9-neighbourhood) using the
  **frozen** Day-6 calibration parameters `(a, b, H, D, U)` fitted once on the
  original unshifted Day-6 model. The criterion is

  `MLL(di, dj) = sum_r logsumexp_c L[r, c]`

  (uniform candidate prior; candidate-independent row constants cancel between
  shifts; higher is better). The shift choice uses only `y`, candidate
  predictions and frozen parameters — it never reads `true_cols` / session-4
  picture labels. Frozen Day-6 parameters were originally fitted on proxy pairs
  (calibration prior artefact, consistent with the brief/Day 8); they are not
  re-fitted while comparing shifts.
- **Shift convention:** output pixel `(h, w)` reads input pixel
  `(h + di, w + dj)`, zero-filled outside the 64×64 frame (identical to
  `cnn.shift_batch`, i.e. content moves by `(-di, -dj)`).
- **Per-shift OCF diagnostic:** zrow + Hungarian + official OCF on `L` with
  frozen calibration, reported for every shift but **never used to select**.
  Selected-shift standalone/fused/summary OCF numbers use the same Day-6
  evaluation re-calibration protocol (re-fit on shifted `mu` true pairs) as all
  previous reported proxy numbers.
- **Fusion/KRR handling:** the brief said to test CNN-only first and only apply
  a winning shift to fusion/KRR. Because the label-free winner was `(0,0)` for
  both mice, the shifted-KRR path was not triggered at runtime (the unshifted
  stored KRR was reused); `compute_t2_krr_scores_for_shift` implements the full
  Day-2 recipe for arbitrary shifts (shift glyphs → `glyph_features` →
  standardise → RBF KRR fit on sessions 1–3 → mean prediction → unlabeled
  session-4 gain rescale) and is verified at shift 0 to reproduce the stored
  T2 KRR score matrix exactly.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python` and idle GPU 7
(`CUDA_VISIBLE_DEVICES=7`, `cuda:0`).

```bash
# Part 1: mixed-decoder summary from saved Day-6/8 JSONs (instant):
$PY -m siclink_lab.scripts.run_mixed_decoder_summary \
    --out siclink_lab/reports/mixed_decoder_summary.json \
    > siclink_lab/reports/day9_logs/mixed_decoder_summary.log 2>&1

# Part 2: coarse {-2..2}^2 T2 label-free shift search + gates/fusion/MBR
# (235.7 s total: gates 16.5 s, search 144.5 s, standalone eval 3.9 s,
# fusion alpha grids + shifted-KRR path 56.5 s, MBR re-check 13.1 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_shift_search \
  --device cuda:0 --grid-radius 2 --alpha 2.5 \
  --out siclink_lab/reports/t2_shift_search.json \
  > siclink_lab/reports/day9_logs/t2_shift_search_coarse.log 2>&1

# Expanded {-6..6}^2 label-free-only check (criterion only; no per-shift OCF):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_shift_search \
  --device cuda:0 --grid-radius 6 --skip-baseline-gates \
  --skip-shift-ocf-diagnostics --skip-fusion --skip-mbr --no-save-selected-mu \
  --out siclink_lab/reports/t2_shift_search_full_grid.json \
  > siclink_lab/reports/day9_logs/t2_shift_search_full_grid.log 2>&1

# Tests:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v > siclink_lab/reports/run_tests_day9.log 2>&1
```

## Results — Part 1: mixed-decoder summary

`reports/mixed_decoder_summary.json` (all checks passed). Selection is
proxy-CV/labelled-proxy optimistic; no retraining.

**Uniform Hungarian on the Day-8 selected model (KRR + calibrated CNN + T2
adapted slot, α=2.5):**

| Task | mice1 | mice2 | Task mean |
|---|---:|---:|---:|
| T1 Hungarian | 100.0000 | 98.9756 | **99.4878** |
| T2 adapted Hungarian | 43.4652 | 25.9000 | **34.6826** |
| T3 Hungarian | 22.4421 | 18.5372 | **20.4896** |
| **3-task mean** | | | **51.5534** |

**Best legal per-task decoder mix on the same Day-8 model at α=2.5** (same
decoder for both mice within a task):

| Task | Chosen decoder | mice1 | mice2 | Task mean | Source |
|---|---|---:|---:|---:|---|
| T1 | Hungarian | 100.0000 | 98.9756 | **99.4878** | Day-6 α=2.5 MBR JSON |
| T2 | Pure MBR | 44.4151 | 26.5073 | **35.4612** | Day-8 adapted `mbr_t2_check` |
| T3 | Pure MBR | 22.6791 | 18.6048 | **20.6419** | Day-6 α=2.5 MBR JSON |
| **3-task mean** | | | | **51.8636** | `(99.487801+35.461159+20.641910)/3 = 51.863623` |

Per-task options compared (same model, α=2.5, T=0.05, 500 Sinkhorn iters):

| Task | Hungarian | Pure MBR | Sinkhorn MAP | Winner |
|---|---:|---:|---:|---|
| T1 | **99.4878** | 98.2845 | 98.6491 | Hungarian |
| T2 adapted | 34.6826 | **35.4612** | 35.3175 | Pure MBR |
| T3 | 20.4896 | **20.6419** | 20.5091 | Pure MBR |

Per-cell oracle diagnostic agrees with the per-task choice on these cells
(T1 both Hungarian; T2 both pure MBR; T3 both pure MBR) → 51.8636.

**Exhaustive saved-MBR-variant check** (`reports/mbr_*.json`, all tasks/variants):

- T3 within the **same α=2.5 Day-6/8 model**: pure MBR **20.6419** is the best
  saved T3 variant (next Sinkhorn MAP 20.5091, Hungarian 20.4896).
- However, the saved **Day-6 α=2.0** MBR JSON has T3 pure MBR **20.7102**,
  which is higher than 20.6419, coming from the slightly different fusion
  α=2.0. Combining it with Day-8 T2 pure MBR (35.4612) and T1 Hungarian
  (99.4878) gives sensitivity mix **51.8864** (different fusion alpha per
  task; still proxy-selected).
- Across all saved JSONs, the Day-7 EB extended report
  `mbr_krr_eb_t2l002_t005_iters500.json` has T2 pure MBR **35.6165** on the
  Day-7 EB T2 model (different from the Day-8 adapted T2 model). Taking best
  saved per task from all MBR JSONs (T1 Hungarian 99.4878, T2 EB pure MBR
  35.6165, T3 α=2.0 pure MBR 20.7102) gives **51.9382**, a clearly labelled
  sensitivity mix across different fusion alphas/models, not the primary
  same-Day-8-model configuration.

So the brief's arithmetic combination **51.8636** is exactly reproduced and is
the best legal per-task decoder mix on the same Day-8 α=2.5 model; the saved
variant search found the slightly higher T3-only 20.7102 (α=2.0), raising the
per-task-alpha mix to 51.8864.

## Results — Part 2: T2 label-free glyph-shift search

### 1. Baseline reproduction gates

`reports/t2_shift_search.json`, `baseline_gate.passed = true`:

- Our shift-0 TTA-averaged ensemble `mu` matches cached Day-6 `mu_candidates` to
  max abs diff `1.14e-5` (mice1) / `8.90e-6` (mice2) (float32 checkpoint/TTA
  averaging round-off); frozen-calibrated score vs stored
  `full_eig_calibrated` max abs diff **0.0**.
- T2 standalone Hungarian official OCF: mice1 40.2893 / mice2 22.8869 → mean
  **31.5881** (exact Day-6/8 gate).
- T2 fused α=2.5 Day-6 baseline: mice1 43.2730 / mice2 25.5087 → mean
  **34.3908** (exact).
- Day-8 adapted T2 fused α=2.5: mice1 43.4652 / mice2 25.9000 → mean
  **34.6826**, unchanged T1/T3 → **51.5534** (exact).

### 2. Coarse grid `{−2..2}²` (25 shifts per mouse)

Selection by label-free frozen-calibration marginal log-likelihood (OCF
diagnostic shown only for interpretation):

| Mouse | Selected shift | MLL at selected | Next-best MLL | MLL gain vs (0,0) | OCF diag at selected | OCF diag best shift (not used) |
|---|---:|---:|---:|---:|---:|---|
| mice1 | **(0, 0)** | 44420.04 | 44364.20 at (0,−1) | 0.0 | 40.2893 | 41.1681 at (0,−1) |
| mice2 | **(0, 0)** | 25569.12 | 25555.39 at (0,−1) | 0.0 | 22.8869 | 22.9677 at (−1,0) |

Top-5 by marginal log-likelihood:

- mice1: (0,0) 44420.04; (0,−1) 44364.20; (+1,0) 44124.63; (−1,0) 44078.99;
  (+1,−1) 44070.50.
- mice2: (0,0) 25569.12; (0,−1) 25555.39; (+1,0) 25550.89; (+1,−1) 25534.37;
  (−1,0) 25524.11.

The label-free criterion peaks at `(0,0)` inside the grid and decreases
smoothly toward all boundaries for both mice; the disclosure-like shifts
(2,−1)/(2,0) have much lower MLL (mice1 43144.23/43234.23; mice2
25412.49/25435.11) and lower OCF diagnostic. Per-shift OCF would have favoured
small non-zero shifts optimistically (e.g. mice1 (0,−1) +0.8788 OCF, mice2
(−1,0) +0.0808), but those shifts are worse under the label-free criterion and
were not selected.

**Expanded grid check (`{−6..6}²`, 169 shifts per mouse, criterion only,
231.9 s total):** `reports/t2_shift_search_full_grid.json` (baseline gates /
per-shift OCF skipped via `--skip-baseline-gates --skip-shift-ocf-diagnostics`;
same label-free frozen-calibration MLL criterion, shared 3-seed T2 checkpoints,
225 raw shifts averaged with TTA radius 1). Selected shift remained **(0,0)
for both mice**: mice1 MLL 44420.04 (best non-zero (0,−1) 44364.20, gap
55.84; (2,−1) 43144.24, (2,0) 43234.23; corners as low as 23108.03); mice2 MLL
25569.12 (best non-zero (0,−1) 25555.39, gap 13.73; (2,−1) 25412.49,
(2,0) 25435.11; corners as low as 17607.61). No shift anywhere in the full
grid beats `(0,0)`.

### 3. Selected-shift evaluation (re-calibrated evaluation protocol)

Selected shift `(0,0)` for both mice → identical to shift-0 baseline (rows
changed vs baseline Hungarian: 0 for both mice):

| Model (T2) | mice1 | mice2 | T2 mean |
|---|---:|---:|---:|
| Standalone calibrated CNN shift 0 / selected | 40.2893 | 22.8869 | **31.5881** |
| Fused α=2.5 Day-6 CNN + KRR shift 0 / selected | 43.2730 | 25.5087 | **34.3908** |
| Fused α=2.5 Day-8 adapted (reference) | 43.4652 | 25.9000 | **34.6826** |

Full T2 α grid for the selected-shift fused model (baseline α grid is
identical; T1/T3 unchanged at Day-6 α=2.5 values):

| α | T2 mean | Mean3 (T1/T3 unchanged) |
|---:|---:|---:|
| 0 (KRR only) | 29.2361 | 49.7378 |
| 0.25 | 32.4654 | 50.8143 |
| 0.5 | 33.4820 | 51.1531 |
| 1.0 | 34.0547 | 51.3440 |
| **1.5 (best T2 on grid)** | **34.4684** | **51.4819** |
| 2.0 | 34.3906 | 51.4560 |
| **2.5 (main)** | **34.3908** | **51.4561** |
| 3.0 | 34.1418 | 51.3731 |
| 4.0 | 33.7566 | 51.2447 |

Note: with the same α applied to *all* tasks (Day-6 reported table), α=1.5
gives overall mean3 51.3527 and α=2.5 gives 51.4561; the "mean3" column above
keeps T1/T3 at their α=2.5 values to show a per-task T2 alpha mix, still below
Day-8 uniform Hungarian 51.5534 and mixed 51.8636.

### 4. T2 MBR re-check on selected-shift fused T2

Day-5 Sinkhorn/MBR with cached contour-proxy utility (T=0.05, 500 iters, β=0;
Sinkhorn reached 500-iter cap with max row-sum error 0.0029/0.0019):

| Fused T2 setting | Hungarian | Pure MBR | Sinkhorn MAP |
|---|---:|---:|---:|
| α=2.5 (main) | 34.3908 | 35.3948 | 35.1107 |
| α=1.5 (T2-best on grid) | 34.4684 | 35.4134 | 35.2100 |

At α=2.5, pure MBR T2 35.3948 plus unchanged T1 Hungarian 99.4878 and T3 pure
MBR 20.6419 gives **51.8415**; at α=1.5, T2 pure MBR 35.4134 gives **51.8477**
— both below the Day-8 mixed-decoder 51.8636 and below Day-8 uniform Hungarian
51.5534 on overall mean3.

## Verdict

- **Mixed decoder:** best legal same-Day-8-model α=2.5 mix is T1 Hungarian
  **99.4878** + T2 adapted pure MBR **35.4612** + T3 pure MBR **20.6419** →
  **51.8636** (vs uniform Hungarian **51.5534**). Decoder per task chosen by
  labelled-proxy CV; optimistic, no retraining. Saved-variant search found T3
  α=2.0 pure MBR **20.7102** (sensitivity mix **51.8864** with Day-8 T2) and
  Day-7 EB T2 pure MBR **35.6165** (all-saved cross-model sensitivity
  **51.9382**), both mixing different fusion alphas/models.
- **Shift search:** label-free marginal log-likelihood selected **(0,0) for
  both mice** on the coarse `{−2..2}²` grid (and expanded `{−6..6}²` check).
  T2 standalone remains **31.5881**, T2 fused α=2.5 **34.3908**, mixed T2 MBR
  **35.3948** → overall best stays **51.8636**; no shift improved T2 or the
  overall best. Per-shift OCF diagnostics were optimistic and not used for
  selection.
- **Did the overall best improve beyond ≈51.8636?** No. The Day-9 best remains
  the explicitly reproduced mixed-decoder **51.8636** (same-model α=2.5), with
  the caveat sensitivity mixes above; shifted/KRR/CNN variants did not exceed
  it. No upload was performed.
- **What remains / next steps:** optional time-shift TTA (5×42 ms bins),
  session-4 self-normalisation and high-confidence hard pseudo-labels were not
  run (time-box); they remain natural next experiments. If hidden session-5
  truly has a display offset, this proxy session4 gives no label-free evidence
  for it; the full-grid label-free check is a stronger negative on our proxy.
  Nested cross-fitted selection of decoder/alpha mixes and an exact
  2748×2748 utility for MBR also remain.

## Tests and artifacts

- Test suite: **95 tests pass** in 213.7 s (`reports/run_tests_day9.log`),
  83 prior tests + 12 new Day-9 tests in `tests/test_day9.py`.
- JSONs: `reports/mixed_decoder_summary.json`,
  `reports/t2_shift_search.json`, `reports/t2_shift_search_full_grid.json`.
- Logs: `reports/day9_logs/mixed_decoder_summary.log`,
  `reports/day9_logs/t2_shift_search_coarse.log`,
  `reports/day9_logs/t2_shift_search_full_grid.log`,
  `reports/run_tests_day9.log`.
