# SiClink Day-15 report — use raw calibrated likelihood directly in Sinkhorn (stop final z-row scoring)

Date: 2026-12-22 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
existing checkpoints/caches/score stores, `data/`, `baseline/`, previous reports
and outputs were left untouched, and **nothing was uploaded**. This is a
proxy-only experiment (no retraining, no actual v5 built). New results/logs are
under `reports/day15_*` and `reports/day15_logs/`; model/score code/files are
`day15.py`, `scripts/run_day15_exp.py`, `scripts/merge_day15_results.py`,
`scripts/eval_day15_t1.py`, `scripts/check_day15_convergence.py`, and
`tests/test_day15.py`.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Score variants / Sinkhorn evaluator | `day15.py` | Pure/normalization helpers `build_score` for (i) raw calibrated CNN likelihood (`cnn_raw`), (ii) row-z-scored CNN (`cnn_zrow`), (iii) existing fused score with final zrow (`fused_zrow`), (iv) fused score **without** final zrow (`fused_raw_noz = zrow(KRR) + α·zrow(CNN)`), (v) additive KRR-zscore + raw calibrated likelihood (`linear_combo = a·zrow(KRR) + b·cnn_raw`). Stable log-domain Sinkhorn is the existing `mbr.sinkhorn_log_domain` (torch float64, 500 iters, tol 1e-6); per block decode pure MBR, MAP, Sinkhorn+Hungarian and Hungarian on the score matrix; exact official-OCF utility lookup. |
| Sharded grid runner | `scripts/run_day15_exp.py` | Loads existing Day-6/8 calibrated CNN stores and KRR store (no retraining); evaluates one global config on every T2/T3 block (2 T2 + 8 T3 sessions); work units `(config, block)` are sharded by `unit_index % num_shards`; writes JSON shards. |
| Merge / aggregation / ranking | `scripts/merge_day15_results.py` | Verifies complete coverage (221 configs × 10 blocks = 2,210 units), reproduces Day-14 baseline gate, aggregates per block/cell/task means and per-session values, ranks all configs for each decoder. |
| T1 evaluation | `scripts/eval_day15_t1.py` | Runs selected global configs on both T1 cells with exact 340×340 official-OCF utility; reports T1 Hungarian/MBR/MAP and combined equal-task means. |
| Convergence check | `scripts/check_day15_convergence.py` | Re-runs baseline, best α-grid config, and best additive-raw-likelihood config at 500 vs 2,000 Sinkhorn iterations; reports row-sum errors and OCF stability. |
| Tests | `tests/test_day15.py` | 14 new tests: raw CNN not row-standardized, zrow reference is row-standardized, fused-no-final-zrow formula/row-std variation, linear combo formula, temperature scaling/validation, cache key rules, exact-U evaluation orientation/aggregation, CPU Sinkhorn invariance to row constants and positive temperature scaling invariance of score-Hungarian, broad global grids, aggregation/ranking, committed Day-15 report gates. |

### Exact comparison protocol

- Existing saved artifacts only: KRR `runs/scores/krr/`; CNN calibrated raw
  likelihood `runs/calibrated/scores/full_eig_calibrated/` (T3) and
  `runs/calibrated/scores/t2_adapt_fused_best_T0.35_l230_r2/` (T2 adapted,
  Day-8 selected model); exact utility `runs/utility/pictures2748_exact.npz`
  (T2/T3) and `runs/utility/task1_heldout340_exact.npz` (T1).
- Every T2/T3 block is a square 2,748×2,748 matrix; decoding keeps the
  per-block permutation constraint (Hungarian / Sinkhorn marginal constraints /
  MBR with exact 2,748×2,748 utility). Official OCF of a decision is evaluated
  by exact-U lookup `U[cols, arange(2748)]`.
- No likelihood is z-scored except in variants explicitly named `zrow`.
  Sinkhorn always uses stable log-domain scaling. Final grid comparisons use
  **500 iterations, tol 1e-6**; convergence row errors are recorded for every
  unit.
- All decoder configs are **global** (same grid parameter for both mice and all
  sessions/cells); no per-cell configs are used for primary numbers. Per-cell
  oracle numbers are labelled exploratory.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`. Only idle GPUs 2–7 were used (`CUDA_VISIBLE_DEVICES=2..7`,
each process `--device cuda:0`).

```bash
# 0. Baseline reproduction (1 config × 10 T2/T3 blocks; 35.9 s on GPU 2):
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.run_day15_exp \
  --device cuda:0 --experiments baseline \
  --out siclink_lab/reports/day15_logs/test_baseline.json

# 1-3. Main grids: raw CNN likelihood, raw fused no-final-zrow (α=2.5),
#      and global α×T grid (140 configs = 1,400 units) in 6 shards on GPUs 2..7
#      (476–574 s wall per shard; script /tmp/opencode/run_day15_grid.sh):
for i in 0 1 2 3 4 5; do
  gpu=$((2+i))
  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 $PY \
    -m siclink_lab.scripts.run_day15_exp --device cuda:0 \
    --experiments raw_cnn raw_fused alpha_grid \
    --num-shards 6 --shard-index $i \
    --out siclink_lab/reports/day15_logs/shard_${i}.json \
    > siclink_lab/reports/day15_logs/shard_${i}.log 2>&1 &
done
wait

# 4. Additive KRR-zscore + raw calibrated CNN likelihood grid (a×b, 80 configs
#    = 800 units) in 6 shards on GPUs 2..7 (322–385 s wall per shard):
for i in 0 1 2 3 4 5; do
  gpu=$((2+i))
  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 $PY \
    -m siclink_lab.scripts.run_day15_exp --device cuda:0 \
    --experiments raw_fusion --num-shards 6 --shard-index $i \
    --out siclink_lab/reports/day15_logs/rawfusion_shard_${i}.json \
    > siclink_lab/reports/day15_logs/rawfusion_shard_${i}.log 2>&1 &
done
wait

# 5. Merge all shards, verify baseline gate, aggregate/rank (2,210 units):
$PY -m siclink_lab.scripts.merge_day15_results \
  siclink_lab/reports/day15_logs/test_baseline.json \
  siclink_lab/reports/day15_logs/{shard_0,shard_1,shard_2,shard_3,shard_4,shard_5,rawfusion_shard_0,rawfusion_shard_1,rawfusion_shard_2,rawfusion_shard_3,rawfusion_shard_4,rawfusion_shard_5}.json \
  --out siclink_lab/reports/day15_results.json

# 6. T1 evaluation for selected global configs (18 configs; 17.5 s on GPU 2):
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.eval_day15_t1 \
  --device cuda:0 --top-k 3 \
  --results siclink_lab/reports/day15_results.json \
  --out siclink_lab/reports/day15_t1_results.json \
  > siclink_lab/reports/day15_logs/eval_t1.log 2>&1

# 7. Convergence check 500 vs 2,000 Sinkhorn iterations (GPU 2):
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.check_day15_convergence \
  --device cuda:0 --iters 500 2000 \
  > siclink_lab/reports/day15_logs/convergence_check.log 2>&1

# 8. Tests: OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 \
#    SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v
```

### Grids

- **Raw CNN standalone (`raw_cnn`)**: T ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2,
  0.5, 1, 2, 5, 10, 20, 50, 100} on `score = ll_CNN_raw` (raw calibrated
  Gaussian likelihood, no row scaling), plus row-z-scored reference
  `zrow(ll_CNN)/0.05`.
- **Raw fused without final zrow (`raw_fused`)**: α=2.5 fixed, T ∈ {0.005,
  0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 2, 5, 10, 20} on
  `S = zrow(KRR) + α·zrow(CNN)` fed as `S/T` directly (no `zrow(S)`).
- **Global α×T grid (`alpha_grid`)**: α ∈ {0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2,
  2.5, 3, 4}; T ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10}; same
  `S ∝ zrow(KRR)+α·zrow(CNN)` without final zrow.
- **Additive raw likelihood fusion (`raw_fusion`)**: logits
  `S = a·zrow(KRR) + b·ll_CNN_raw` with a ∈ {0.25, 0.5, 1, 2, 5, 10, 20, 40},
  b ∈ {0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128} (no temperature scaling;
  `score` itself is the logit matrix).

## Results

### 0. Baseline reproduction (exact 2,748×2,748 utility, official OCF)

The existing pipeline `zrow(zrow(KRR)+2.5·zrow(CNN))/0.05`, 500 Sinkhorn iters,
pure MBR reproduces Day-14/9 exactly (`reports/day15_results.json`
`baseline_gate_vs_day14`, passed; max abs diff vs the 4-decimal stored reference
constants 4.35e-5):

| Task / decoder | mice1 | mice2 | Task mean |
|---|---:|---:|---:|
| T2 pure MBR (baseline) | 44.4135 | 26.5331 | **35.4733** |
| T3 pure MBR (baseline) | 22.6896 | 18.6127 | **20.6511** |
| **Equal-task (T1 Hungarian 99.4878 + T2/T3 pure MBR)** | | | **51.8707** |
| T2 Sinkhorn MAP | 44.4054 | 26.2297 | 35.3175 |
| T3 Sinkhorn MAP | 22.5914 | 18.4268 | 20.5091 |
| T2 Hungarian (score / Sinkhorn+Hungarian) | 43.4652 | 25.9000 | 34.6826 |
| T3 Hungarian (score / Sinkhorn+Hungarian) | 22.4421 | 18.5372 | 20.4896 |

Note: for square blocks, Sinkhorn+Hungarian on `logP = S/T − u_r − v_c` has the
same objective as Hungarian on `S` (row/column offsets are constants over a
permutation), so `sinkhorn_hungarian == score_hungarian` identically in all
tables below.

### 1. Sinkhorn on raw calibrated CNN likelihood (standalone)

Pure MBR on `ll_CNN_raw / T` (same global T for both cells/tasks); selected
points of the broad T grid:

| T | T2 raw MBR | T3 raw MBR | Equal-task (T1 Hung. baseline) |
|---:|---:|---:|---:|
| 0.005 | 32.4931 | 19.6747 | 50.5519 |
| 0.02 | 32.2679 | 19.6842 | 50.4799 |
| 0.05 | 32.4228 | 19.7209 | 50.5438 |
| 0.2 | 32.4248 | 19.9187 | 50.6104 |
| 0.5 | 33.2386 | 20.8576 | 51.1946 |
| **1.0 (grid best both tasks)** | **34.1471** | **21.7791** | **51.8047** |
| 2.0 | 32.6390 | 20.7096 | 50.9455 |
| 5.0 | 25.3383 | 18.5111 | 47.7791 |
| 10.0 | 20.2571 | 17.6769 | 45.8073 |
| 20.0 | 18.2964 | 17.1398 | 44.9747 |
| 100.0 | 16.8479 | 16.2272 | 44.1876 |

Reference row-z-scored CNN standalone (`zrow(ll_CNN)/0.05`): pure MBR T2
33.1478 / T3 19.9067; Sinkhorn MAP T2 32.8431 / T3 19.7768; Hungarian
(score/Sinkhorn) T2 32.1395 / T3 19.6321. Raw CNN Hungarian (on `ll_CNN_raw`)
is T2 32.2622 / T3 19.6756. Best raw MBR at **T=1.0** beats the row-z-scored
standalone Hungarian by **+2.0076 T2** and **+2.1470 T3** (and beats zrow
Sinkhorn MBR by +0.9993 T2 / +1.8724 T3). Per-cell raw MBR T=1.0:
T2 mice1 42.9013, mice2 25.3928; T3 mice1 23.1798, mice2 20.3784 (top-1
0.2707/0.0648 T2, 0.0499/0.0205 T3). Raw MAP at T=1.0 is lower: T2 33.3152 /
T3 19.8077. The T optimum is broad around 0.5–2 and the same global T=1 is best
for both T2 and T3.

### 2. Raw fused score without final zrow (α=2.5)

Pure MBR on `(zrow(KRR)+2.5·zrow(CNN))/T` directly (no second zrow):

| T | T2 pure MBR | T3 pure MBR | Equal-task (T1 Hung. baseline) |
|---:|---:|---:|---:|
| 0.005 | 34.7776 | 20.4579 | 51.5744 |
| 0.05 | 34.7993 | 20.5091 | 51.5987 |
| 0.1 | 34.9539 | 20.5649 | 51.6689 |
| 0.15 | 35.4325 | 20.6344 | 51.8516 |
| 0.2 | 35.8542 | 20.7350 | 52.0257 |
| 0.3 | 36.1305 | 21.1026 | 52.2403 |
| **0.5 (grid best)** | **35.6767** | **21.7578** | **52.3074** |
| 0.75 | 33.4069 | 22.2230 | 51.7059 |
| 1.0 | 30.2758 | 22.1652 | 50.6430 |
| 2.0 | 22.9990 | 20.5465 | 47.6777 |
| 10.0 | 17.9921 | 17.5841 | 45.0213 |

Best global raw-fused T=0.5 beats baseline equal-task 51.8707 by **+0.4367**
(T2 36.1305 at T=0.3 is higher T2; T3 22.2230 at T=0.75 is higher T3). Cells
at T=0.5: T2 44.0593/27.2941, T3 23.6193/19.8964. At T=0.5 pure MBR beats
MAP (T2 35.7356 / T3 20.7557) and Hungarian (T2 34.7318 / T3 20.5100;
equal-task 51.5765) on task means. The no-final-zrow curve is a smooth ridge:
T≤0.1 approaches the old fused Hungarian; T≈0.2–0.5 improves both tasks;
T≥1 collapses T2 while T3 peaks around 0.75–1.

### 3. Global α×T grid (no final zrow)

Best pure-MBR setting per global α (T grid above):

| α | Best T | T2 | T3 | Equal-task (T1 Hung. baseline) |
|---:|---:|---:|---:|---:|
| 0 (KRR only) | 0.1 | 31.1298 | 18.6631 | 49.7602 |
| 0.1 | 0.1 | 32.5798 | 19.2189 | 50.4289 |
| 0.25 | 0.2 | 33.2948 | 20.4643 | 51.0823 |
| 0.5 | 0.2 | 34.9489 | 20.9910 | 51.8092 |
| 0.75 | 0.2 | 35.9457 | 21.0492 | 52.1609 |
| 1.0 | 0.2 | 36.3270 | 21.0766 | 52.2971 |
| **1.5** | **0.2** | **36.4761** | **21.0976** | **52.3538** |
| 2.0 | 0.5 | 35.1343 | 22.1121 | 52.2447 |
| 2.5 | 0.5 | 35.6767 | 21.7578 | 52.3074 |
| 3.0 | 0.5 | 36.0329 | 21.5183 | 52.3463 |
| 4.0 | 0.5 | 35.8578 | 21.2212 | 52.1889 |

Best global **α=1.5, T=0.2** pure MBR: T2 **36.4761**, T3 **21.0976**,
equal-task **52.3538** (**+0.4831** vs 51.8707); cells T2 44.8789/28.0734,
T3 23.1376/19.0576. Nearly tied: α=3.0, T=0.5 gives 52.3463 (T2 36.0329 /
T3 21.5183; cells 44.7244/27.3413 and 23.4576/19.5790). The top region α≈1–3,
T≈0.2–0.5 is broad (many configs >52.2). The α=1.5,T=0.2 config improves **all
10** T2/T3 blocks versus baseline (T2 deltas +0.4654/+1.5403; T3 sessions
deltas +0.3806, +0.2114, +1.0492, +0.1509, +0.2158, +0.4043, +0.5068,
+0.6529). T3 prefers slightly higher T (0.5–1) than T2 (0.2–0.5), so a single
global T is a compromise; T1 Hungarian reference baseline is unchanged.

### 4. Additive KRR z-score + raw calibrated likelihood (`a·zrow(KRR) + b·ll_CNN_raw`)

Because raw likelihood helped CNN standalone, the grid below tests adding KRR
row-z-scored evidence directly to the raw calibrated likelihood. Pure-MBR
equal-task means (with T1 Hungarian baseline 99.4878) over the full global grid:

| a \ b | 0.25 | 0.5 | 1.0 | 2.0 | 4.0 | 8.0 | 16.0 | 32.0 | 64.0 | 128.0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 49.09 | 51.35 | 51.98 | 51.27 | 50.74 | 50.69 | 50.57 | 50.49 | 50.47 | 50.46 |
| 0.5 | 49.63 | 51.67 | 52.13 | 51.39 | 50.81 | 50.72 | 50.59 | 50.49 | 50.47 | 50.47 |
| 1.0 | 50.51 | 52.19 | 52.37 | 51.49 | 50.92 | 50.75 | 50.59 | 50.51 | 50.48 | 50.47 |
| **2.0** | 51.68 | **52.61** | 52.54 | 51.81 | 51.19 | 50.83 | 50.69 | 50.55 | 50.50 | 50.47 |
| 5.0 | 51.73 | 52.32 | 52.45 | 52.01 | 51.51 | 51.11 | 50.82 | 50.64 | 50.55 | 50.48 |
| 10.0 | 50.95 | 51.40 | 51.80 | 51.98 | 51.69 | 51.44 | 51.03 | 50.81 | 50.59 | 50.52 |
| 20.0 | 50.16 | 50.49 | 51.00 | 51.49 | 51.83 | 51.57 | 51.31 | 50.97 | 50.76 | 50.59 |
| 40.0 | 49.58 | 49.91 | 50.32 | 50.84 | 51.36 | 51.67 | 51.51 | 51.27 | 50.98 | 50.77 |

Best global config: **a=2.0, b=0.5** (logits `2·zrow(KRR) + 0.5·ll_CNN_raw`),
pure MBR:

| Metric | mice1 | mice2 | Task mean | Δ vs baseline |
|---|---:|---:|---:|---:|
| T2 pure MBR | 45.1914 | 26.9802 | **36.0858** | **+0.6125** |
| T3 pure MBR | 24.0530 | 20.4669 | **22.2599** | **+1.6088** |
| **Equal-task (T1 Hungarian 99.4878)** | | | **52.6112** | **+0.7405** |

It improves **all 10** T2/T3 blocks versus baseline: T2 +0.7780/+0.4471 (mice1/
mice2); T3 sessions mice1 +1.5488, +0.4688, +2.3752, +1.0606 and mice2
+1.6385, +1.8914, +1.8821, +2.0047. The peak is interior and broad: neighbors
a=2,b=1 → 52.5410 (T2 35.8987/T3 22.2366), a=5,b=1 → 52.4504 (36.7383/
21.1251), a=1,b=1 → 52.3707 (35.1629/22.4613), a=5,b=0.5 → 52.3159
(36.6854/20.7747). At a=2,b=0.5 pure MBR beats MAP (T2 36.0157 / T3 20.6131,
equal-task 52.0389) and Hungarian (T2 34.8273 / T3 20.2411, equal-task
51.5187 with T1 Hungarian baseline; same-decoder Hungarian all tasks 51.4796).
Sinkhorn converged early on 9/10 blocks at 500 iterations (max row-sum error
0.001323). Top-1 picture accuracy may drop while OCF rises because pure MBR
optimizes expected OCF (winner T1 0.2893/0.0702, T3 0.0559/0.0201 vs baseline
T2 0.2911/0.0990, T3 0.0648/0.0285) — the selected glyphs are visually closer
on average even when not the exact picture.

### 5. Task-1 check (`reports/day15_t1_results.json`)

Selected global configs evaluated on both T1 cells (340×340 exact utility):

| Config | T1 Hungarian | T1 pure MBR | T1 MAP | Equal-task (T1 Hung. 99.4878 + T2/T3 MBR) | Same-decoder pure-MBR equal-task |
|---|---:|---:|---:|---:|---:|
| baseline α=2.5/T=0.05 zrow-final | 99.4878 | 98.2845 | 98.6491 | 51.8707 | 51.4697 |
| α=1.5 no-final-zrow T=0.2 | 99.2926 | 96.1709 | 96.5956 | 52.3538 | 51.2482 |
| raw CNN T=1 standalone | 99.1749 | 98.8272 | 98.8272 | 51.8047 | 51.5845 |
| **a=2, b=0.5 raw fusion** | **99.3705** | **98.7550** | **98.9166** | **52.6112** | **52.3669** |

For the winning config, T1 keeps working: Hungarian 99.3705 (mice1 100.0000,
mice2 98.7411), pure MBR 98.7550 (100.0000 / 97.5100), MAP 98.9166; only
−0.1173 vs the baseline T1 Hungarian 99.4878. With the existing T1 Hungarian
model kept unchanged (99.4878), the mixed equal-task mean is **52.6112**; with
the same pure-MBR setting on all three tasks it is **52.3669** (+0.8973 over
baseline uniform pure-MBR 51.4697 and +0.4962 over current best 51.8707).

### 6. Stability across cells/sessions, oracle views, convergence

- **Winner stability:** a=2,b=0.5 improves all 10 T2/T3 blocks (both mice, all
  four T3 sessions per mouse, both T2 sessions); gains are not driven by one
  cell. The raw-likelihood T grid optimum T=1 is the same global optimum for
  both T2 and T3 standalone; raw-fused T≈0.2–0.5 and α-grid top region
  α≈1–3,T≈0.2–0.5 are broad. T2 favours somewhat sharper/less CNN-weighted
  settings than T3, as expected from the much larger T2 raw likelihood row std
  (median ~13.9 vs ~3.1 T3), so the global winner is a compromise; per-cell
  oracle is slightly higher (exploratory, not a fair single setting):
  per-cell best pure MBR cells task2/mice1 45.1914 (winner itself), mice2
  29.0278 (a=5,b=0.5), task3/mice1 24.1835 and mice2 20.7391 (a=1,b=1) →
  task means 37.1096 / 22.4613 → equal-task with T1 Hungarian **53.0196**.
  Per-task oracle: T2 36.7383 (a=5,b=1, T3 21.1251), T3 22.4613 (a=1,b=1,
  T2 35.1629).
- **Convergence** (`reports/day15_convergence_check.json`, 188.6 s): at 500
  iterations baseline max row-sum error 0.00485 (0/10 blocks reached tol 1e-6),
  winner a=2,b=0.5 0.001323 (9/10 reached tol), α=1.5/T=0.2 0.00342 (3/10).
  At 2,000 iterations: baseline row error 0.000952, T2 35.4733, T3 20.6510
  (0.0001 T3 change vs 500); α=1.5/T=0.2 row error 0.000458, T2 36.4761,
  T3 21.0976 (5/10 at tol, unchanged); winner a=2,b=0.5 row error 0.000335,
  T2 36.0858, T3 22.2599 (9/10 at tol, unchanged). OCF values are stable to
  ≤1e-4 despite the strict 1e-6 tol not being reached on the hardest sharp
  blocks; the Sinkhorn posterior decoding is not sensitive to the
  500-iteration cap in the reported OCF differences.

## Verdict and proposed v5 config (not built)

**Yes — row-z-scoring before Sinkhorn is not optimal on our proxies.** The
calibrated Gaussian likelihood carries useful cross-row confidence/scale
information that the second `zrow(S)` discards:

1. Raw calibrated CNN likelihood standalone (T=1, pure MBR) beats the
   row-z-scored standalone pipeline on both tasks (+1.0 T2 / +1.87 T3 over zrow
   Sinkhorn MBR; +2.01 T2 / +2.15 T3 over zrow Hungarian), and T3 standalone
   (21.7791) already beats the current fused baseline T3 (20.6511).
2. Removing only the final `zrow` from the existing fusion with T tuned gives
   up to **52.3538** (α=1.5,T=0.2; T2 36.4761 / T3 21.0976) — +0.4831 over
   51.8707.
3. Additive fusion of row-z-scored KRR evidence with the **raw** calibrated
   likelihood is best: `S = 2·zrow(KRR) + 0.5·ll_CNN_raw`, pure MBR on `S`
   directly (no z-score, no temperature division), exact utility, 500 Sinkhorn
   iterations: T2 **36.0858**, T3 **22.2599**, mixed equal-task **52.6112**
   (+0.7405 over 51.8707), improving all 10 blocks and keeping T1 Hungarian at
   99.4878 (or 99.3705 on the same S; uniform pure-MBR all tasks 52.3669).

**Proposed global config for a possible v5 actual run (not built here):**
for T2 and T3 use raw calibrated Gaussian likelihood `ll_CNN_raw` (Day-6
calibrated full-eigenbasis model; candidate-independent row terms may be
dropped since Sinkhorn is row-shift invariant), fuse as
`S = 2.0 · zrow(KRR_raw) + 0.5 · ll_CNN_raw`, feed `S` directly to the
existing log-domain Sinkhorn (T=1, 500 iterations, tol 1e-6) and decode pure
MBR with the exact 2,748×2,748 utility; keep T1 Hungarian (baseline T1
Hungarian 99.4878). This is a proxy-selected config (optimistic); hidden-test
performance is unknown and no actual v5 was built or uploaded.

## Artifacts and tests

- Results/logs: `reports/day15_results.json` (2,210 units, 221 configs),
  `reports/day15_t1_results.json` (18 configs), `reports/day15_convergence_check.json`,
  `reports/day15_logs/` (shard JSONs/logs, T1 log, convergence log).
- New code: `day15.py`, `scripts/run_day15_exp.py`,
  `scripts/merge_day15_results.py`, `scripts/eval_day15_t1.py`,
  `scripts/check_day15_convergence.py`, `tests/test_day15.py`.
- Tests: **167 tests pass in 60.362 s** (`reports/day15_logs/tests_all.log`),
  153 prior tests + 14 new Day-15 tests in `tests/test_day15.py`.

## Approximations and honesty notes

- All numbers are proxy-cell official-OCF estimates using labelled-proxy
  Day-6/8 calibration and global hyperparameters selected on those same proxy
  cells (optimistic convention as in all previous days). No retraining and no
  hidden-test OCF estimate; actual v5 was not built and **nothing was
  uploaded**.
- The exact utility matrix is stored float32 (Day 14); official OCF lookup via
  that matrix has ≤4e-7 storage rounding. Proxy T2 uses the Day-8 adapted
  calibrated store; T2/T3 utility evaluation uses exact U, not the contour
  proxy.
- T1 standalone references differ slightly between the Day-6 non-adapted T2
  store (31.5881) and the Day-8 adapted store used here (32.1395 Hungarian /
  33.1478 zrow Sinkhorn MBR); the comparison against zrow above uses the same
  adapted store as the baseline pipeline.
- The winning `a=2,b=0.5` and α/T settings are proxy-tuned; the broad
  top region and all-block positive deltas support robustness on these proxy
  cells, but session-5 hidden-test shift/model mismatch cannot be measured
  locally.
