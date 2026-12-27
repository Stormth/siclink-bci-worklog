# SiClink Day-5 report — Sinkhorn posterior + OCF-aware MBR decoding (no retraining)

Date: 2026-12-19 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified and nothing was uploaded. Score and
utility caches live under `runs/` (git-ignored); result JSONs/logs live under
`reports/`. No KRR or CNN model was retrained.

## Reproduction and setup

- Checked out `1f5d69a` (Day-4 state), Python
  `/home/2026/guotianhang/venvs/RL/bin/python`, `OMP_NUM_THREADS=4
  OPENBLAS_NUM_THREADS=4`, idle GPU 7 (`CUDA_VISIBLE_DEVICES=7`, `cuda:0`).
- Existing Day-4 stores: `runs/scores/krr` and
  `runs/scores/cnn_seed{0,1,2}_tta1` (float64 raw score matrices; rows =
  samples, columns = candidates, higher is better).
- Reconstructed Day-4 fused matrix per block exactly as in `fusion.py`:
  `E_seed = mean_s zrow(CNN_s)` for seeds 0,1,2 (TTA radius 1) and
  `S = zrow(KRR) + 1.0 * E_seed`; decoding applies `zrow(S)` then Hungarian.
- Candidate/row order (documented in `scores.py` and asserted in
  `mbr.py`/`run_mbr_cv.py`):
  - **T1**: 340 held-out pictures in split-manifest order (ascending sorted);
    rows (targets) and columns (candidates) are the same held-out set.
  - **T2**: 2748 training pictures in picture-index order `0..2747`; rows are
    the 4-repeat validation groups, columns are pictures `0..2747`.
  - **T3**: four independent 2748×2748 blocks (session1..session4) per mouse,
    same picture order `0..2747`; blocks are decoded independently and pooled
    for per-(task,mouse) OCF.
- **Baseline reproduction from caches:** zrow + Hungarian + official OCF gave
  T1 92.6013 (mice1 99.3175 / mice2 85.8851), T2 31.0145 (37.7650 / 24.2641),
  T3 19.0292 (20.4613 / 17.5971), **equal 3-task mean 47.5484**, matching the
  Day-4 report to 4 decimals.

## Utility matrices

Utility orientation is always
`U[j, i] = utility(prediction = crisp glyph j, reference = crisp glyph i)`.
The diagonal is 100 (identical crisp glyphs). Matrices are saved under
`runs/utility/` (git-ignored):

- `runs/utility/task1_heldout340_exact.npz` — exact official OCF matrix for
  the 340 held-out pictures (340×340, float64). Built with the official GPU
  wrapper `ocf.score_crisp_indices` in row chunks of 8, batch_size 512:
  **115,260 ordered off-diagonal pairs in 120.0 s** (~960 pairs/s effective
  including chunk/heterogeneous-pair overhead). Diagonal = 100.
  Off-diagonal values range 0.1685–73.9917 (mean 11.5744); matrix is
  asymmetric (`max |U - U.T| = 13.4313`) because OCF aligns the reference to
  the prediction.
- `runs/utility/pictures2748_contour_proxy.npz` — 2748×2748 contour proxy for
  T2 and T3 (same candidate set/order, saved as float64; 60 MB). Exact
  2748×2748 official OCF requires 7,549,104 ordered off-diagonal pairs.
  Benchmarking the official GPU wrapper on the idle RTX 4090 (warm,
  batch_size 512) gave ~1,800 pairs/s, i.e. **~1.1–1.8 h**, far above the
  brief's ~10 min cutoff, so a documented fast contour proxy was used.

### Fast contour proxy definition and validation

For each crisp glyph the KRR directional-energy feature vector is the 768-dim
nonnegative block (8×8-pooled squared oriented second derivatives at scales
σ=1,2,4 and 4 directions, already used by `krr.glyph_features`). With
`f = directional_features ** 2` (power 2 chosen by validation below),

```
U_proxy[j, i] = 100 * sum_k min(f_jk, f_ik) / sum_k max(f_jk, f_ik)
```

(diagonal exactly 100 by construction; computed in float64 chunks on GPU in
a few seconds). The proxy is symmetric (no per-pair registration), unlike
exact OCF; its rows/columns still follow the same documented orientation.

Validation against exact official OCF on 4,095 random ordered off-diagonal
pairs from the 2748 pictures (`seed=42`, exact OCF computed with the official
GPU wrapper, batch_size 512):

- Exact OCF: mean 11.7143, std 4.8923, range 1.2815–67.8636.
- Proxy: mean 23.4060, std 6.0985, range 3.6442–76.0822.
- **Spearman ρ = 0.7238, Pearson r = 0.7682** (exact OCF is shifted lower
  and more skewed than the proxy, but pair ordering is strongly aligned).
- Orientation/asymmetry check on the exact T1 matrix: heldout manifest
  positions 35 and 288 (pictures 229 and 2373) give
  `U[35,288] = OCF(pred=229, ref=2373) = 31.0667` vs
  `U[288,35] = OCF(pred=2373, ref=229) = 17.6354` (difference 13.4313);
  first heldout pair positions 0/1 gives 4.6552 vs 7.7172. The exact matrix
  asymmetry and direct scorer checks confirm the ordered
  prediction/reference convention.
- Validation JSON: `reports/mbr_utilities.json`; log:
  `reports/day5_logs/utility_validation.log`.

Orientation was verified with direct pair checks on the exact T1 matrix and
exact OCF scorer: `U[j,i]` matches `OCF(pred=crisp j, ref=crisp i)` (see
`tests/test_mbr.py::UtilityTests::test_exact_ocf_utility_diagonal_and_orientation`);
non-trivial asymmetric pairs confirm the ordered prediction/reference
convention. The proxy is symmetric by construction, and utility shapes are
checked against canonical candidate lists before every decode so rows and
columns cannot be mixed.

## Decoding variants

Implemented in `mbr.py` / `scripts/run_mbr_cv.py`:

- Baseline: `Z = zrow(S)` → Hungarian.
- Log-domain Sinkhorn on `Z / T` (row-max shift, alternating row/column
  log-normalization `logP = A - u[:,None] - v[None,:]`, max 50 iterations,
  tolerance 1e-6, PyTorch float64 on GPU; NumPy backend tested for parity).
  Measured maximum row/column sum errors are reported in the JSON
  (`sinkhorn_diagnostics_by_T`).
- Sinkhorn MAP (`argmax P` per row) and Sinkhorn + Hungarian on `log P`.
- Pure MBR: per row `argmax_j sum_i P[r,i] U[j,i]` = argmax of `P @ U.T`;
  all predictions checked to be valid candidate indices.
- MBR-blended: `Z + beta * zrow(P @ U.T)` → Hungarian for
  `beta ∈ {0, 0.1, 0.25, 0.5, 1.0}` (`beta=0` is bit-identical to baseline).
- Official OCF scoring of every decoded prediction uses the official crisp
  glyph scorer with a memoized pair cache, so every reported number is
  exact official OCF on the seed-0 proxy cells.

### Main global grid (KRR + 3-seed CNN-TTA, α=1.0, 50 Sinkhorn iterations max)

Command as in README; full JSON:
`reports/mbr_krr_cnn_seed_ens_tta.json`, log:
`reports/day5_logs/mbr_krr_cnn_seed_ens_tta.log`. Total runtime **861.5 s**
(~14.4 min; 117,919 new OCF pairs scored, 119,854 cached; loads/fuses
11–15 s, baseline OCF 27.7 s, grid dominated by exact OCF scoring of unseen
decoded prediction pairs). Baseline reproduced **47.5484** (T1 92.6013,
T2 31.0145, T3 19.0292).

| Method | T1 | T2 | T3 | **3-task mean** | vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline zrow + Hungarian | 92.6013 | 31.0145 | 19.0292 | **47.5484** | — |
| Sinkhorn MAP, best T=0.05 | 92.5759 | 31.5938 | 19.1687 | **47.7794** | +0.2310 |
| Sinkhorn+Hungarian (all T) | 92.6013 | 31.0145 | 19.0292 | **47.5484** | 0.0000 |
| Pure MBR, best T=0.05 | 92.9380 | 31.8455 | 19.2715 | **48.0183** | **+0.4699 (+0.99%)** |
| MBR blend, best β=1, T=0.05 | 93.4506 | 31.3507 | 19.0310 | **47.9441** | +0.3957 |
| **Pure MBR T=0.05, 500-iter sensitivity** | 92.9380 | 31.8429 | 19.2822 | **48.0210** | **+0.4727** |

**Verdict:** yes — Sinkhorn posterior + OCF-aware MBR improves the Day-4 best
fused matrix. The largest honest single global setting is **pure MBR at
T=0.05** (50-iter grid: **48.0183**, +0.4699; 500-iter sensitivity:
**48.0210**, +0.4727). All six proxy cells improve over baseline with pure
MBR T=0.05 (T1 m1 99.3175→99.5081, T1 m2 85.8851→86.3679, T2 m1
37.7650→38.5565, T2 m2 24.2641→25.1345, T3 m1 20.4613→20.6749, T3 m2
17.5971→17.8682). Sinkhorn+Hungarian is exactly unchanged from baseline for
every tested T. Sinkhorn MAP and MBR-blend also improve over baseline but less
than pure MBR. The improvement is modest (~+0.47 points, ~+1.0% relative) and
uses a contour-proxy utility for T2/T3 (exact for T1).

### Full T-grid tables (50 Sinkhorn iterations max)

#### Sinkhorn MAP (`argmax P` per row; predictions may repeat)

| T | T1 m1 | T1 m2 | T2 m1 | T2 m2 | T3 m1 | T3 m2 | T1 | T2 | T3 | **3-task mean** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 99.5081 | 85.6437 | 38.3785 | 24.8091 | 20.6431 | 17.6943 | 92.5759 | 31.5938 | 19.1687 | **47.7794** |
| 0.1 | 98.5866 | 83.0884 | 38.6239 | 24.9371 | 20.7474 | 17.8050 | 90.8375 | 31.7805 | 19.2762 | **47.2980** |
| 0.2 | 98.0586 | 79.0212 | 37.6077 | 24.8554 | 20.8780 | 17.7706 | 88.5399 | 31.2315 | 19.3243 | **46.3652** |
| 0.5 | 92.0673 | 66.9251 | 34.5007 | 22.8198 | 20.3659 | 17.5913 | 79.4962 | 28.6602 | 18.9786 | **42.3783** |
| 1 | 83.8558 | 50.1053 | 28.8722 | 20.7273 | 19.4109 | 16.8562 | 66.9806 | 24.7998 | 18.1335 | **36.6380** |
| 2 | 72.3733 | 38.3726 | 25.8787 | 19.0482 | 18.2513 | 15.9466 | 55.3730 | 22.4634 | 17.0990 | **31.6451** |

#### Sinkhorn + Hungarian on `log P`

| T | T1 m1 | T1 m2 | T2 m1 | T2 m2 | T3 m1 | T3 m2 | T1 | T2 | T3 | **3-task mean** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 0.1 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 0.2 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 0.5 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 1 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 2 | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |

#### Pure MBR (`argmax_j (P @ U.T)[r,j]`)

| T | T1 m1 | T1 m2 | T2 m1 | T2 m2 | T3 m1 | T3 m2 | T1 | T2 | T3 | **3-task mean** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 99.5081 | 86.3679 | 38.5565 | 25.1345 | 20.6749 | 17.8682 | 92.9380 | 31.8455 | 19.2715 | **48.0183** |
| 0.1 | 98.8042 | 82.7428 | 38.9065 | 25.4418 | 21.0619 | 18.2365 | 90.7735 | 32.1741 | 19.6492 | **47.5323** |
| 0.2 | 97.0789 | 72.4894 | 34.3744 | 22.7809 | 21.4545 | 18.2731 | 84.7841 | 28.5776 | 19.8638 | **44.4085** |
| 0.5 | 73.7169 | 38.7570 | 19.2468 | 17.0352 | 17.4645 | 16.0084 | 56.2369 | 18.1410 | 16.7364 | **30.3714** |
| 1 | 31.8609 | 21.1628 | 15.6557 | 15.3802 | 15.0950 | 14.9110 | 26.5119 | 15.5180 | 15.0030 | **19.0109** |
| 2 | 18.1417 | 17.0192 | 14.1567 | 14.6115 | 13.9677 | 14.3132 | 17.5805 | 14.3841 | 14.1405 | **15.3683** |

#### MBR-blended `Z + beta * zrow(P @ U.T)` + Hungarian

Mean3 grid (β=0 is baseline):

| beta | T=0.05 | T=0.1 | T=0.2 | T=0.5 | T=1 | T=2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 47.5484 | 47.5484 | 47.5484 | 47.5484 | 47.5484 | 47.5484 |
| 0.1 | 47.9021 | 47.6776 | 47.6319 | 47.4794 | 47.3828 | 47.6988 |
| 0.25 | 47.7961 | 47.6258 | 47.4869 | 47.3606 | 47.4294 | 47.4908 |
| 0.5 | 47.9103 | 47.6735 | 47.4439 | 47.0070 | 47.1892 | 47.2486 |
| 1 | **47.9441** | 47.6706 | 47.1167 | 46.2131 | 46.0185 | 46.9128 |

Task means per β:

| β | T | T1 | T2 | T3 | mean3 |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.05 | 93.4028 | 31.2328 | 19.0705 | 47.9021 |
| 0.1 | 0.1 | 92.5651 | 31.3423 | 19.1253 | 47.6776 |
| 0.1 | 0.2 | 92.5545 | 31.2563 | 19.0850 | 47.6319 |
| 0.1 | 0.5 | 92.4770 | 30.9189 | 19.0423 | 47.4794 |
| 0.1 | 1 | 92.1506 | 30.9533 | 19.0445 | 47.3828 |
| 0.1 | 2 | 92.9982 | 31.0492 | 19.0489 | 47.6988 |
| 0.25 | 0.05 | 92.9527 | 31.3954 | 19.0402 | 47.7961 |
| 0.25 | 0.1 | 92.5185 | 31.2704 | 19.0886 | 47.6258 |
| 0.25 | 0.2 | 92.2627 | 31.0825 | 19.1154 | 47.4869 |
| 0.25 | 0.5 | 92.2386 | 30.8261 | 19.0170 | 47.3606 |
| 0.25 | 1 | 92.3227 | 30.9754 | 18.9900 | 47.4294 |
| 0.25 | 2 | 92.4124 | 31.0423 | 19.0178 | 47.4908 |
| 0.5 | 0.05 | 93.2803 | 31.4203 | 19.0302 | 47.9103 |
| 0.5 | 0.1 | 92.7905 | 31.1175 | 19.1126 | 47.6735 |
| 0.5 | 0.2 | 92.3396 | 30.8369 | 19.1551 | 47.4439 |
| 0.5 | 0.5 | 91.7708 | 30.2004 | 19.0497 | 47.0070 |
| 0.5 | 1 | 92.2386 | 30.3695 | 18.9595 | 47.1892 |
| 0.5 | 2 | 91.9342 | 30.8538 | 18.9578 | 47.2486 |
| 1 | 0.05 | 93.4506 | 31.3507 | 19.0310 | 47.9441 |
| 1 | 0.1 | 92.6847 | 31.2316 | 19.0954 | 47.6706 |
| 1 | 0.2 | 91.7347 | 30.4834 | 19.1320 | 47.1167 |
| 1 | 0.5 | 90.1405 | 29.4729 | 19.0261 | 46.2131 |
| 1 | 1 | 89.3403 | 29.7775 | 18.9377 | 46.0185 |
| 1 | 2 | 91.3536 | 30.3946 | 18.9903 | 46.9128 |

### Final per-cell OCF for best global setting (pure MBR T=0.05)

50-iteration main grid (`reports/mbr_krr_cnn_seed_ens_tta.json`):

| Cell | Baseline | Pure MBR T=0.05 | Δ |
|---|---:|---:|---:|
| T1 mice1 | 99.3175 | 99.5081 | +0.1906 |
| T1 mice2 | 85.8851 | 86.3679 | +0.4828 |
| T2 mice1 | 37.7650 | 38.5565 | +0.7914 |
| T2 mice2 | 24.2641 | 25.1345 | +0.8704 |
| T3 mice1 | 20.4613 | 20.6749 | +0.2136 |
| T3 mice2 | 17.5971 | 17.8682 | +0.2711 |
| **Task means** | **92.6013 / 31.0145 / 19.0292** | **92.9380 / 31.8455 / 19.2715** | |
| **3-task mean** | **47.5484** | **48.0183** | **+0.4699** |

500-iteration sensitivity (`reports/mbr_sensitivity_t005_iters500.json`,
145.4 s): pure MBR T=0.05 cells 99.5081 / 86.3679 / 38.5008 / 25.1849 /
20.7153 / 17.8491 → task means 92.9380 / 31.8429 / 19.2822, **mean3 48.0210**.
Other 500-iter settings at T=0.05: Sinkhorn MAP 47.7794; Sinkhorn+Hungarian
47.5484; MBR-blend best β=0.5 47.9093 (β=1 47.9089).

### Optional seed0+TTA check (T=0.05, 500 Sinkhorn iterations)

`reports/mbr_seed0_tta_t005_iters500.json` (119.5 s). Baseline reproduced
Day-4 seed0+TTA fusion **47.4094** (T1 92.4593, T2 30.7826, T3 18.9862).
At T=0.05: Sinkhorn MAP 47.5059; Sinkhorn+Hungarian 47.4094 (unchanged);
pure MBR 47.5198 (T1 91.8367, T2 31.4340, T3 19.2887); MBR-blend β=1
**47.5922** (T1 92.8773, T2 30.8767, T3 19.0226). Improvement direction is
consistent with the seed-ensemble result, though smaller for pure MBR.

### Sinkhorn convergence diagnostics and limitations

- At T≥0.5, Sinkhorn converged to tolerance 1e-6 in 5–29 iterations (max
  row-sum error <1e-6, column-sum error ~1e-15). At T=0.05/0.1/0.2 the
  50-iteration cap was insufficient (max row-sum errors 0.1381 / 0.0223 /
  0.0228 respectively; column errors ~1e-15 because the last step normalizes
  columns). The 500-iteration T=0.05 sensitivity reduced the max row-sum error
  to 0.0042 and changed the pure-MBR mean by only +0.0027 (48.0183→48.0210),
  with per-row prediction changes small (on T3/mice1/session1, pure-MBR
  predictions changed on 23/2748 rows from 50→100 iters, 3 from 100→200, and
  0 from 200→500 or 500→2000). Still, the T=0.05 posterior is near the
  boundary where Sinkhorn converges slowly; reported results should be read
  with that caveat.
- T=0.05 was the smallest tested temperature (best global for MAP/pure
  MBR/blend), so lower T (e.g. 0.02–0.04) was not explored; optimum may lie
  at or below the grid boundary.
- T2/T3 utility uses the validated contour proxy (Spearman 0.7238 with exact
  OCF on random pairs), not exact per-pair OCF; T1 uses exact OCF. Results on
  T2/T3 may shift with exact 2748×2748 OCF utilities (which exceed the
  ~10 min budget). A full exact matrix would take roughly 1.1–1.8 h on one
  RTX 4090 at the measured 1.2–1.8k pairs/s.
- Pure MBR does not enforce uniqueness; it selects per-row argmax and all
  returned indices were checked valid (`0 <= col < n_candidates`) in every
  block/T. Ties were not specially broken (continuous proxy/OCF values make
  exact ties rare). Sinkhorn MAP likewise allows repeated predictions.
- Sinkhorn+Hungarian on `log P` gave exactly the baseline assignment for all
  six T values tested, so diagonal scaling did not change the Hungarian
  assignment here.
- Global T/β were selected on the seed-0 proxy cells; proxy results are not a
  guarantee on the hidden test set. T1/T2/T3 candidate/row ordering was
  asserted against `block_layout` before every decode; no upload was done.

### Tests and commands

- New tests: `tests/test_mbr.py` (11 tests: proxy shape/diagonal/candidate
  order, exact OCF utility diagonal/orientation, save/load/shape errors,
  Sinkhorn row/col sums & shift invariance, NumPy/Torch parity, MBR identity &
  permutation orientation, β=0 baseline identity & large-T uniform posterior,
  shape-mismatch errors, OCF cache diagonal/memoization, cached-utility
  alignment).
- Full suite command:
  `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v`
  → **59 tests passed in 44.067 s** (`reports/run_tests_day5.log`). Log of
  `test_mbr` alone: `reports/day5_logs/test_mbr.log`.
- Utility build log: `reports/day5_logs/build_utilities.log`; validation log:
  `reports/day5_logs/utility_validation.log`; grid log:
  `reports/day5_logs/mbr_krr_cnn_seed_ens_tta.log`; sensitivity logs:
  `reports/day5_logs/mbr_sensitivity_t005_iters500.log`,
  `reports/day5_logs/mbr_seed0_tta_t005_iters500.log`.
- Utility matrices in git-ignored `runs/utility/`: `task1_heldout340_exact.npz`
  (908 KB), `pictures2748_contour_proxy.npz` (58 MB).
