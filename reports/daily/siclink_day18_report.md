# SiClink Day-18 report — actual v5 archive (Day-15 raw-LL T2/T3 + Day-17 T1 slot/raw-Hungarian)

Date: 2026-12-22 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`.
Nothing was uploaded; the archive is not uploaded. No CNN backbone or KRR retraining. The Day-17 label-free Task-1
readout-slot adaptation was rerun (its predictions were not persisted on Day 17)
and cached under `runs/final_v5/actual_cache/`. Existing `actual_v1/v2/v3/v4`
archives and all previous caches/utilities/report gates were verified unchanged
by SHA-256 before and after the run.

## Archive and headline numbers

- Archive: `outputs/actual_v5/kaggle_submission.zip`
- Size: **5,272,968 bytes**
- SHA-256: **`8ac5a177a1c6f1658cf59c29931340ae13f06a51c5b00a17df97cefd35a51c44`**
- Diagnostics: `outputs/actual_v5/diagnostics.json` and identical mirror
  `reports/day18_diagnostics.json`
- Runs: **180.1 s** on GPU 4 (`CUDA_VISIBLE_DEVICES=4`) with the cached T1 slot
  predictions; T1 slot adaptation itself took ~240 s on first computation
  (Day-17 timing 238.8 s). No upload.

Built configuration:

| Area | Actual v5 settings |
|---|---|
| T1 | Day-17 self-trained per-session readout slot: posterior T=1.5 on v3 zrow-fused scores, current-session init, 200 epochs, L2 pull 30, lr 1e-3, frozen backbone/shared readout, 10-seed average; frozen Day-6 per-session calibration (n=20); fuse `fused = zrow(KRR) + 2.5 * zrow(calibrated_CNN_slot)`; **Hungarian directly on raw `fused` (no final zrow)**. No Day-15 raw-LL scoring for T1; **no EB template**. |
| T2 | Same v3/v4 4→5 slot session-5 self-training (T=0.35, L2=30, 2 rounds × 20 epochs, 10 seeds, existing settings; adaptation posterior still uses v3 zrow-fused α=2.5 convention). Same fixed v3 shifts: mice1 `(-1,0)`, mice2 `(0,-1)`. Final score: **`S = 2.0 * zrow(KRR_raw) + 0.5 * ll_CNN_raw`**, fed **directly** to Sinkhorn (`S/T`, **T=1**, 500 iters, tol 1e-6, **no final zrow**), **pure MBR** with the exact 2748×2748 official-OCF utility. |
| T3 | Same frozen Day-6 per-session calibration (κ=2.0), same conformations/path as v3/v4. Final score/decode identical Day-15 global config: `S = 2.0 * zrow(KRR_raw) + 0.5 * ll_CNN_raw`, Sinkhorn T=1, 500 iters, no final zrow, pure MBR exact 2748×2748 utility. |

All 10 T2/T3 blocks and both T1 cells use the same global recipe (no per-cell
setting selection). Full recipe, block diagnostics, gates and comparisons are
in `reports/day18_diagnostics.json`.

## What was implemented

| File | Purpose |
|---|---|
| `day18.py` | Reusable Day-18 layer: Day-15 additive raw-LL config constants, `raw_fusion_krr_cnn_ll` (`2*zrow(KRR)+0.5*ll_CNN_raw`), no-final-zrow `pure_mbr_decode_raw_score` (log-domain Sinkhorn directly on `S/T`, pure MBR exact-U orientation `P @ U.T`), T1 raw-fused Hungarian, Day-17 slot-step wrapper `compute_t1_slot_block`, compact comparison aggregation, SHA manifest / JSON helpers. |
| `scripts/run_actual_v5.py` | End-to-end actual v5 build: protected SHA manifest, Day-6 calibration/transform parity gates, T1 baseline + slot-adapted raw-Hungarian path, verified read-only v4 KRR/T3-CNN cache reuse, T2 adaptation + Day-15 decode, T3 Day-15 decode, zip pack + basic/extended validation, v3/v4 row comparisons, diagnostics/report mirrors. |
| `tests/test_day18.py` | 13 new tests: Day-18 constants, Day-15 score-formula equivalence, no-final-zrow T1 Hungarian, raw-score no-zrow MBR equivalence with Day-15 evaluator + torch/numpy parity, asymmetric utility orientation, validation errors, comparison aggregation, v5 defaults, diagnostics/recipe/gate/artifact/archive/comparison/report checks. |
| `reports/DAY18.md`, `README.md` | This report and README Day-18 update. |

New git-ignored runtime artifacts: `outputs/actual_v5/{kaggle_submission.zip,diagnostics.json}`,
`runs/final_v5/actual_cache/t1_slot_adapted_{mice1,mice2}.npz`.
New committed reports/logs: `reports/day18_diagnostics.json`,
`reports/day18_v5_vs_v3_comparison.json`, `reports/day18_v5_vs_v4_comparison.json`,
`reports/day18_t2_shift_search.json`, `reports/day18_logs/run_actual_v5.log`,
`reports/DAY18.md`.

### Commands (from `/work/2026/guotianhang/siclink`)

`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`.

```bash
CUDA_VISIBLE_DEVICES=4 PYTHONUNBUFFERED=1 $PY \
  -m siclink_lab.scripts.run_actual_v5 --device cuda:0 \
  > siclink_lab/reports/day18_logs/run_actual_v5.log 2>&1

OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day18_logs/tests_all.log 2>&1
```

## Gates (all passed)

| Gate | Result |
|---|---|
| Protected artifacts unchanged | 36 files before/after, identical paths and SHA-256 (`all_sha256_identical=true`). Includes v1/v2/v3/v4 archives, v3/v4 actual caches, exact/proxy utilities, Day-17 candidate utility/seed caches, saved Day-15/17 report gates. |
| Known archive SHA checks | v3 zip still `f548837e72ba95cbb33c00f7181201b51b69d8cc6a55248258f3d232bb777ca1`; v4 zip still `dd0dbeb444790f2c567db6b3baecb7b6ad7b85788b469404b72001497d3b86b4`. |
| Day-6 calibrated score reproduction | max abs diff **0.0** for all 6 cells. |
| Final target-transform parity with Day-6 | max abs diff **0.0** for all 6 cells, all 10 seeds. |
| Saved v3/v4 proxy baselines | Day-15 saved baseline gate vs Day-14 passed (T2 35.4733 / T3 20.6511, max abs diff 4.35e-5); Day-17 saved T1 baseline gate passed. |
| T1 baseline reproduction | reconstructed from v3 caches + Day-6 calibration + v3 zrow-fused Hungarian = **2509/2720 = 92.24%**, pseudo-OCF **94.3899** (diagnostic vs 59.31 only), passed. |
| T1 Day-17 slot recipe reproduction | identical to saved Day-17 T=1.5/current-init 10-seed result: **2543/2720 = 93.49%**, pseudo-OCF **95.2602**, agreement count exact, pseudo-OCF abs diff **0.0**; all 8 per-block agreement/OCF values identical to `day17_selftrain.json`. Seed feature cache parity max abs diff 3.34e-7 (mice1) / 4.05e-7 (mice2). |
| T2/T3 Day-15 recipe assertions | 10/10 blocks: T=1, 500 Sinkhorn iters requested, no final zrow, `score_fed_directly_as_logits_scaled_by_1_over_T=true`, pure MBR, score `a=2.0, b=0.5, kind=linear_combo`; exact utility `kind=exact_official_ocf`, shape 2748×2748, diagonal 100. |
| Sinkhorn convergence | 9/10 blocks reached tol 1e-6; every block's row/col errors recorded in diagnostics. Max row-sum error **0.003719** on T2 mice1 (hit 500 iters, col err 1.55e-15); all other blocks row error ≤ 9.82e-7. T3 iterations 41–416; T2 mice2 74 iters. |
| Final archive validation | basic + extended **passed**: 30,200 rows/unique IDs, ID set equals test union, 64×64 mode-L crisp binary PNGs equal packed arrays, T1 all 8 blocks exact permutations of the 340 candidate `images_bin`, T2/T3 every prediction a binarised training picture, `uploaded=false`. |

### T2/T3 per-block convergence / predicted distribution

| Block | unique classes | entropy | Sinkhorn iters | max row-sum err | posterior mean row-max |
|---|---:|---:|---:|---:|---:|
| task2/mice1/session5 | 1850 | 7.3468 | 500 (cap) | 3.719e-3 | 0.2234 |
| task2/mice2/session5 | 549 | 5.3558 | 74 | 8.480e-7 | 0.0277 |
| task3/mice1/session1 | 1115 | 6.4294 | 53 | 9.423e-7 | 0.0595 |
| task3/mice1/session2 | 1262 | 6.6661 | 81 | 8.612e-7 | 0.0775 |
| task3/mice1/session3 | 1067 | 6.2839 | 416 | 9.817e-7 | 0.0570 |
| task3/mice1/session4 | 1203 | 6.5214 | 147 | 9.443e-7 | 0.0704 |
| task3/mice2/session1 | 576 | 5.4466 | 67 | 9.804e-7 | 0.0265 |
| task3/mice2/session2 | 712 | 5.7009 | 64 | 8.849e-7 | 0.0328 |
| task3/mice2/session3 | 731 | 5.7937 | 41 | 8.699e-7 | 0.0334 |
| task3/mice2/session4 | 772 | 5.8770 | 54 | 9.819e-7 | 0.0354 |

Predicted class counts are lower than v3/v4 because the Day-15 raw-LL posterior
is much flatter (proxy mean row entropy 5.62 vs baseline 1.68) and pure MBR
maps average posterior mass toward high-utility candidates; there is no total
collapse (minimum 549 distinct classes). This is expected for the Day-15
recipe but is an actual-v5 behavior not directly measurable without labels.

## Changes vs v3 / v4

Full row comparisons: `reports/day18_v5_vs_v3_comparison.json`,
`reports/day18_v5_vs_v4_comparison.json`; compact per task/mouse summaries are
also in `reports/day18_diagnostics.json`.

| Comparison | Overall changed | T1 | T2 | T3 |
|---|---:|---:|---:|---:|
| v5 vs v3 | **20,669 / 30,200 = 68.440%** | 81 / 2,720 = 2.978% | 3,349 / 5,496 = 60.935% | 17,239 / 21,984 = 78.416% |
| v5 vs v4 | **20,528 / 30,200 = 67.974%** | 81 / 2,720 = 2.978% | 3,308 / 5,496 = 60.189% | 17,139 / 21,984 = 77.961% |

By task/mouse (changed / rows):

| Task/mouse | vs v3 | vs v4 |
|---|---:|---:|
| task1/mice1 | 28 / 1360 (2.06%) | 28 / 1360 (2.06%) |
| task1/mice2 | 53 / 1360 (3.90%) | 53 / 1360 (3.90%) |
| task2/mice1 | 942 / 2748 (34.28%) | 917 / 2748 (33.37%) |
| task2/mice2 | 2407 / 2748 (87.59%) | 2391 / 2748 (87.01%) |
| task3/mice1 (4 sessions) | 7892 / 10992 (71.80%) | 7847 / 10992 (71.39%) |
| task3/mice2 (4 sessions) | 9347 / 10992 (85.03%) | 9292 / 10992 (84.53%) |

Per-block changed rows vs v4: T1 blocks 0/0/26/2 (mice1 s1–s4) and
26/5/22/0 (mice2 s1–s4); T2 mice1 917/2748, mice2 2391/2748; T3 mice1
2071/1817/2069/1890 and mice2 2362/2358/2269/2303 of 2748. The large T2/T3
change fractions are the intended consequence of replacing the sharp v3/v4
zrow-scored Sinkhorn posterior with Day-15 raw-LL scoring + pure MBR; whether
that improves the hidden score is unknown (see warnings).

## Proxy expectations — kept separate and not summed

**T2/T3 (true held-out-label proxy, Day-15, exact utility; optimistic
proxy-selected config):**

| Task | v3/v4 baseline | v5 Day-15 config | Δ |
|---|---:|---:|---:|
| T2 pure MBR | 35.4733 | **36.0858** | +0.6125 |
| T3 pure MBR | 20.6511 | **22.2599** | +1.6088 |

All 10 T2/T3 proxy blocks improved on Day 15. These are labelled-proxy
estimates; actual hidden-test performance can differ and could regress.

**T1 (diagnostic vs public 59.31 v40 predictions ONLY — not ground truth, not a
true-label OCF, and NOT compatible with the T2/T3 proxy numbers above; do not
add them together):**

| T1 diagnostic | v3 baseline | actual v5 |
|---|---:|---:|
| Agreement with 59.31 | 2509/2720 = 92.24% | **2543/2720 = 93.49%** (+34 rows) |
| Pseudo-OCF vs 59.31 | 94.3899 | **95.2602** (+0.8703) |
| mice1 agr / pseudo-OCF | 1315 / 97.8616 | **1334 / 98.8299** |
| mice2 agr / pseudo-OCF | 1194 / 90.9182 | **1209 / 91.6905** |

Per-block T1 vs 59.31 diagnostic (agreement/340, pseudo-OCF):
mice1 s1 334/99.2994, s2 338/99.7732, s3 324/96.5456, s4 338/99.7016;
mice2 s1 267/83.8323, s2 334/98.6214, s3 290/89.2467, s4 318/95.0615.
The T1 pseudo-OCF is inflated relative to actual LB and is only an A/B
diagnostic; Day-16 estimated actual T1 is likely ~91–93%, not 99.5.

## Warnings and honesty notes

- T2/T3 Day-15 improvements are labelled-proxy estimates selected on the same
  proxy cells; actual v5 hidden performance is unknown and could regress.
- T1 self-trained slot benefit is small and measured only against the 59.31
  pseudo-reference; it was not validated on true held-out labels here.
  The raw-fused-Hungarian change is likewise a permutation-objective fix, not a
  new trained model.
- **No cross-session EB lambda=0.25 template** was used (Day-17 true-label
  proxy showed large harm; treated as likely 59.31-reference overfitting).
- **No 59.31 predictions** were used as labels, training targets, template
  inputs, features, reranking signals, or blend components; they were only used
  for post-hoc T1 diagnostic evaluation/gates.
- No CNN backbone or KRR retraining; the Day-17 label-free readout-slot
  adaptation was rerun because Day-17 did not persist its slot predictions,
  then cached in `runs/final_v5/actual_cache/`.
- T2/T3 exact utility is stored float32 (Day-14 official-pair re-check max abs
  diff 4.16e-7). Sinkhorn T2 mice1 did not reach tol 1e-6 within 500 iterations
  (row error 0.0037), matching Day-15's observation that OCF is stable despite
  strict tol not always being reached; no 2000-iter re-decode was run here.
- T2 shifts are fixed v3 Day-12 label-free selections (mice1 `(-1,0)`, mice2
  `(0,-1)`); no new shift search.
- Nothing was uploaded; `uploaded=false`.

## Tests and artifacts

- New tests: `tests/test_day18.py` (13 tests).
- Full suite: **205 tests pass in 84.9 s** (`reports/day18_logs/tests_all.log`),
  192 prior tests + 13 new Day-18 tests.
- Key artifacts: `outputs/actual_v5/kaggle_submission.zip`,
  `outputs/actual_v5/diagnostics.json`, `reports/day18_diagnostics.json`,
  `reports/day18_v5_vs_v3_comparison.json`,
  `reports/day18_v5_vs_v4_comparison.json`,
  `reports/day18_t2_shift_search.json`, `reports/day18_logs/run_actual_v5.log`.
