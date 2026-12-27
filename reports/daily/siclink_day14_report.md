# SiClink Day-14 report — exact 2748×2748 official-OCF utility matrix and MBR re-evaluation

Date: 2026-12-22 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/`, `baseline/`, previous utility cache, previous outputs
(`outputs/actual_v1`, `outputs/actual_v2`, `outputs/actual_v3`) and all
previous score stores were left untouched, and **nothing was uploaded**. The
new exact utility cache is `runs/utility/pictures2748_exact.npz` (git-ignored).
The new validated archive is `outputs/actual_v4_exactutil/kaggle_submission.zip`
(git-ignored); diagnostics mirror is `reports/day14_diagnostics.json`.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Exact utility builder | `exact_utility.py`, `scripts/build_exact_pictures_utility.py` | Ordered `U[j,i] = official OCF(prediction=crisp picture j, reference=crisp picture i)` for all 2,748 training pictures (7,552,704 ordered pairs) using the official GPU scorer `baseline/src/ocf/score.py` via `ocf.score_crisp_indices`; memory-safe batches (`batch_size=512`, row chunks 32); contiguous balanced row shards merged with shape/coverage/diagonal checks; compressed float32 npz in existing Day-5 utility format; no symmetrization. |
| Exact utility verification/summary | `scripts/analyze_exact_utility.py` | Re-opens saved exact npz, checks shape/indices/diagonal, re-scores deterministic ordered pairs with the official scorer (orientation check), full off-diagonal asymmetry and exact-vs-contour-proxy Spearman/Pearson, shard timing summary. |
| Saved-posterior proxy MBR comparison | `proxy_mbr_eval.py`, `scripts/run_proxy_mbr_exact_eval.py` | Loads existing saved fused scores (no retraining), builds **one** Sinkhorn posterior per block (`T=0.05`, 500 iters, tol 1e-6, torch GPU), decodes pure MBR with proxy and exact `U` from that shared posterior, evaluates official OCF by exact-U lookup `U_exact[cols, arange(2748)]`, reports per-cell/task means, top-1, agreement/changed rows, plus Day-6/8 reproduction gates and optional variants. |
| Actual v4 inference | `scripts/run_actual_v2.py` (`--version v4` support), `scripts/run_actual_v4.py` | Same v3 inference path/models/scores/transforms/calibration/shifts/T2 adaptation/α=2.5/T=0.05/500 iters; only T2/T3 pure MBR utility is `runs/utility/pictures2748_exact.npz`. New v4 output/report/cache paths; v2/v3 defaults preserved. |
| Tests | `tests/test_day14.py` | 12 new tests (153 total): fake-scorer orientation/shape/batch-pairing/determinism, diagonal detection, shard coverage, real-CPU exact OCF orientation, save/merge round-trip/metadata/rejection, comparison statistics, shared-posterior MBR decisions/evaluation/aggregation, cached exact utility shape/diagonal/gpu spot-checks, Day-14 proxy report gates, v4 wrapper defaults, v4 diagnostics/archive validation. |
| Docs | `README.md`, `reports/DAY14.md` | Commands, timings, results, limitations. |

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`. At launch GPUs 2–7 were idle (GPU 0/1 belonged to
other users; an other-user process later appeared on GPU 2 and was left
untouched). Only GPUs 2–7 were used for shards, then GPU 3/4 for evaluation/v4.

```bash
# 1. Exact utility matrix: 6 contiguous row shards, one per idle GPU 2..7.
#    /tmp/opencode/run_day14_utility.sh ran for s=0..5 on gpu=2+s:
for s in 0 1 2 3 4 5; do
  gpu=$((2+s))
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$gpu \
    PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.build_exact_pictures_utility \
    --shard-index $s --num-shards 6 --device cuda:0 --batch-size 512 \
    --row-chunk 32 --shard-dir siclink_lab/runs/utility/day14_exact_shards \
    --log-json siclink_lab/reports/day14_logs/exact_shard${s}.json \
    > siclink_lab/reports/day14_logs/exact_shard${s}.log 2>&1 &
done
wait

# 2. Merge shards into compressed exact npz (2.5 s):
$PY -m siclink_lab.scripts.build_exact_pictures_utility --merge \
  --num-shards 6 --shard-dir siclink_lab/runs/utility/day14_exact_shards \
  --out siclink_lab/runs/utility/pictures2748_exact.npz \
  --summary-json siclink_lab/reports/day14_exact_utility.json

# 3. Verification + exact-vs-proxy summary (full off-diagonal correlation +
#    official pair re-check on GPU 3):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 $PY \
  -m siclink_lab.scripts.analyze_exact_utility --device cuda:0 \
  --out siclink_lab/reports/day14_exact_utility.json \
  > siclink_lab/reports/day14_logs/analyze_exact_utility.log 2>&1

# 4. Re-evaluate saved proxy T2/T3 MBR with exact vs contour-proxy U
#    (66.8 s on GPU 3, includes optional T3 alpha=2.0 and T2 Day-6 baseline):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_proxy_mbr_exact_eval \
  --device cuda:0 --extra-t3-alpha 2.0 --include-t2-day6-baseline \
  --out siclink_lab/reports/day14_proxy_mbr_exact.json \
  > siclink_lab/reports/day14_logs/proxy_mbr_exact.log 2>&1

# 5. Actual v4 inference (same v3 path, exact utility; cache copied from v3
#    into a new v4 cache dir with cp -n; 158.1 s on GPU 4):
mkdir -p siclink_lab/runs/final_v4/actual_cache siclink_lab/runs/final_v4/shift_search
cp -n siclink_lab/runs/final_v3/actual_cache/* siclink_lab/runs/final_v4/actual_cache/
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v4 --device cuda:0 \
  > siclink_lab/reports/day14_logs/run_actual_v4.log 2>&1

# 6. v3 vs v4 row comparison:
$PY -m siclink_lab.scripts.compare_submissions \
  --zip-a siclink_lab/outputs/actual_v3/kaggle_submission.zip \
  --zip-b siclink_lab/outputs/actual_v4_exactutil/kaggle_submission.zip \
  --json siclink_lab/reports/day14_v3_v4_comparison.json \
  > siclink_lab/reports/day14_logs/compare_v3_v4.log 2>&1

# 7. Full test suite (153 tests):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day14_logs/tests_all.log 2>&1
```

## Results — 1. Exact official-OCF utility matrix

All 6 shards completed exit 0. Per-shard time was **1068.9–1180.1 s** (max
19.7 min wall; sum 6,634.8 shard-seconds ≈ 110.6 shard-min; 1,066.5–1,177.4
pairs/s per GPU ≈ 6.4k pairs/s aggregate). Every shard reported `diagonal_ok=true`
and finite scores. Merge/round-trip validation took 2.5 s.

- Output: `runs/utility/pictures2748_exact.npz`, **26,471,434 bytes** (~26 MB
  compressed, float32 storage; official GPU scores are ~float32 precision, the
  old float64 proxy is untouched at 58 MB).
- SHA-256: `de33bb50b92d641470b15ff6dbe3b5e3213912810f9b096840519473388a321f`.
- Shape `(2748, 2748)`, indices `0..2747`, `kind="exact_official_ocf"`,
  `symmetrized=false`, orientation `U[j,i] = OCF(pred=j, ref=i)`.
- Diagonal: min = max = **100.0** for all 2,748 entries (also scored by the
  official scorer, not overwritten).
- Range: min **0.018368**, max **100.0** (off-diagonal max **84.7152**),
  off-diagonal mean **11.7430**, std **4.8624**.
- **Asymmetry:** out of 7,548,756 ordered off-diagonal entries, **7,548,754
  (99.9999735%)** differ from their transpose (`U[j,i] != U[i,j]`); max
  |U−Uᵀ| = **18.1162**, mean |U−Uᵀ| = **1.1179**, signed mean 0.0 (positive
  50.0% / negative 50.0%). The proxy is exactly symmetric (max |U−Uᵀ| = 0.0).
  The matrix was computed ordered (both orientations), never symmetrized.
- **Exact vs contour proxy** over all 7,548,756 off-diagonal entries:
  Spearman **0.720082** (Pearson **0.760669**); 200k-pair sample seed 42:
  Spearman 0.718248, Pearson 0.758746 (consistent with Day-5 sampled 0.7238).
  Proxy mean 23.3433 vs exact mean 11.7752; proxy min 0.7090 vs exact min
  0.0184.
- **Official pair re-check:** deterministic 16 ordered pairs (diagonals,
  both orientations of 0/1, 17/1342, 2747/0, 0/2747 and 8 seed-42 random
  off-diagonal pairs) re-scored through the official GPU scorer: max abs diff
  **4.16e-7**, mean **1.73e-7** (float32 storage rounding; passed `<1e-6`).
  Orientation verified: stored `U[j,i]` equals `OCF(pred=j, ref=i)` and is
  asymmetric.

## Results — 2. Saved-proxy MBR re-evaluation (no retraining)

Same saved posteriors/fused matrices, one Sinkhorn posterior per block shared by
both utilities (`T=0.05`, 500 iters, tol 1e-6; max row-sum error 0.00485 T3 /
0.00278 T2; posterior mean row entropy 1.29–2.29 T3, 1.75–2.10 T2). Official
OCF of every decision is evaluated via the exact utility. Day-6/Day-8 proxy
reference values and Hungarian baselines reproduce to **max abs diff 2.46e-8**
(float32 exact-U storage rounding): T3 proxy pure MBR 22.6791 / 18.6048, T3
Hungarian 22.4421 / 18.5372; T2 proxy pure MBR 44.4151 / 26.5073, T2 Hungarian
43.4652 / 25.9000.

### Primary comparison, T=0.05 / 500 iters, α=2.5 (official OCF)

| Task | Decision utility | mice1 | mice2 | Task mean | Δ vs proxy |
|---|---|---:|---:|---:|---:|
| T3 | Contour proxy | 22.6791 | 18.6048 | **20.6419** | — |
| T3 | **Exact OCF** | 22.6896 | 18.6127 | **20.6511** | **+0.0092** |
| T2 | Contour proxy | 44.4151 | 26.5073 | **35.4612** | — |
| T2 | **Exact OCF** | 44.4135 | 26.5331 | **35.4733** | **+0.0121** |

Changed rows / agreement and top-1:

| Task/cell | Changed rows | Changed fraction | Agreement | Top-1 proxy → exact |
|---|---:|---:|---:|---|
| T3 mice1 (4 sessions, 10,992 rows) | 290 | 2.638% | 97.362% | 0.06477 → 0.06477 |
| T3 mice2 (4 sessions, 10,992 rows) | 426 | 3.876% | 96.124% | 0.02875 → 0.02848 |
| T3 overall (21,984 rows) | 716 | 3.257% | 96.743% | — |
| T2 mice1 (2,748 rows) | 111 | 4.039% | 95.961% | 0.29294 → 0.29112 |
| T2 mice2 (2,748 rows) | 136 | 4.949% | 95.051% | 0.09898 → 0.09898 |
| T2 overall (5,496 rows) | 247 | 4.494% | 95.506% | — |

Per-session T3 (official OCF; proxy → exact, delta, changed):

| Session | mice1 proxy → exact (Δ, changed) | mice2 proxy → exact (Δ, changed) |
|---|---|---|
| session1 | 20.7382 → 20.7070 (−0.0312, 64/2748) | 19.0660 → 19.2257 (+0.1597, 172/2748) |
| session2 | 25.8558 → 25.9604 (+0.1045, 91/2748) | 17.6551 → 17.6759 (+0.0207, 88/2748) |
| session3 | 20.3667 → 20.4166 (+0.0499, 60/2748) | 19.1746 → 19.1216 (−0.0530, 106/2748) |
| session4 | 23.7555 → 23.6744 (−0.0811, 75/2748) | 18.5233 → 18.4276 (−0.0957, 60/2748) |
| T2 proxy | 44.4151 → 44.4135 (−0.0016, 111/2748) | 26.5073 → 26.5331 (+0.0258, 136/2748) |

Optional checks (same settings, cheap; not primary):

| Variant | Proxy task mean | Exact task mean | Δ | Changed rows |
|---|---:|---:|---:|---:|
| T3 α=2.0 (Day-6 model) | 20.7102 | 20.7211 | +0.0109 | 281 (mice1) / 428 (mice2) of 10,992 |
| T2 Day-6 baseline α=2.5 (non-adapted store) | 35.3948 | 35.5878 | **+0.1931** | 104/2748 (mice1), 133/2748 (mice2) |

No temperature grid was run: only the requested T=0.05 / 500 iters setting
(with optional α=2.0 for T3 and the Day-6 T2 baseline above). Exact U helps
both primary task means, but the gains are small (+0.009 T3, +0.012 T2; in
the Day-9 mixed decoder with unchanged T1 Hungarian 99.4878, proxy mixed
51.8636 → exact 51.8707, +0.0071 mean3). One cell (T2 mice1) is slightly
negative and two of four T3 sessions per mouse are negative, so on proxy the
change is small/noisy, not a large decisive gain. The larger optional T2
Day-6 baseline gain (+0.193) is notable but is not the selected Day-8 model.

## Results — 3. Actual v4 archive (built because exact U helped proxy task means)

Re-ran the actual v3 inference path with `scripts/run_actual_v4.py` (same
10-seed full-data models/checkpoints, full-data KRR refits, exact Day-6 target
transforms and calibration, fixed Day-12 T2 shifts `mice1 (-1,0)`,
`mice2 (0,-1)`, T1 Hungarian, T2 4→5 slot self-training, α=2.5, pure MBR
T=0.05/500 iters; only utility changed to exact). Runtime **158.1 s** on GPU 4
(v3 was 174.5 s; T3 CNN prediction caches reused; T2 adaptation 111.1 s,
T3 blocks 17.0 s, validation 16.7 s). Day-6 calibrated-score gate max abs diff
**0.0** for all 6 cells; final target-transform parity passed for all 6 cells;
`comparison_vs_v3_diagnostics` recorded; `uploaded=false`.

- Archive: `outputs/actual_v4_exactutil/kaggle_submission.zip`, 7,580,499
  bytes, SHA-256 `dd0dbeb444790f2c567db6b3baecb7b6ad7b85788b469404b72001497d3b86b4`.
- Diagnostics: `outputs/actual_v4_exactutil/diagnostics.json` and mirror
  `reports/day14_diagnostics.json`, 105,166 bytes, SHA-256
  `6d0dcd5a3aac3c80d547b8c3847344bb22042a17c093a5aeeb286b17a773d416`.
- Validation: basic + extended **passed** (re-opened zip: 30,200 unique IDs,
  header/row count, every prediction valid 64×64 mode-L crisp binary PNG
  equal to packed predictions; T1 all 8 blocks exact permutations of 340
  candidate `images_bin`; T2/T3 all binarised training pictures; `uploaded=false`).
- v3 archive untouched: SHA-256 still `f548837e72ba95cbb33c00f7181201b51b69d8cc6a55248258f3d232bb777ca1`.

### v3 → v4 row changes (`reports/day14_v3_v4_comparison.json`)

Overall **1,173 / 30,200 rows changed = 3.884%** (payload-changed rows equal
image-changed rows; 29,027 unchanged). **T1 unchanged: 0/2,720 (0.000%)** all
8 blocks. T2 329/5,496 (5.986%); T3 844/21,984 (3.839%). By block:

| Block | Changed/rows | Fraction |
|---|---:|---:|
| task1 all 8 blocks | 0/340 each | 0.000% |
| task2/mice1/session5 | 103/2748 | 3.748% |
| task2/mice2/session5 | 226/2748 | 8.224% |
| task3/mice1/session1 | 82/2748 | 2.984% |
| task3/mice1/session2 | 94/2748 | 3.421% |
| task3/mice1/session3 | 95/2748 | 3.457% |
| task3/mice1/session4 | 74/2748 | 2.693% |
| task3/mice2/session1 | 176/2748 | 6.405% |
| task3/mice2/session2 | 117/2748 | 4.258% |
| task3/mice2/session3 | 111/2748 | 4.039% |
| task3/mice2/session4 | 95/2748 | 3.457% |

Predicted-class distributions remain healthy (no collapse): v4 T2 unique
classes 2,334 / 2,127 (v3 2,338 / 2,137), entropies 7.7073 / 7.5892 (v3
7.7081 / 7.5940); v4 T3 unique classes 2,311–2,366 (mice1) / 2,132–2,267
(mice2) with entropies 7.672–7.724, close to v3; T1 blocks remain exact
340-class permutations with identical margins. Diagnostics comparison against
v3 shows `unique_classes_delta` between −13 and +12 across T2/T3 blocks (T1
unique classes/margins identical) and calibration b means unchanged.

## Tests and artifacts

- Test suite: **153 tests pass in 72.835 s** (`reports/day14_logs/tests_all.log`),
  141 prior tests + 12 new Day-14 tests in `tests/test_day14.py`.
- Reports/artifacts: `reports/day14_exact_utility.json` (SHA-256
  `c52ff3e38124db27265898648ace1b593e31192ca17a89ceaa74e33f36d4ca9f`),
  `reports/day14_proxy_mbr_exact.json` (2,112,147 bytes, SHA-256
  `4593b8ab26837ed5fdb1f029d3a086c3eb37d5286fcdb03b76a69f348d5a6847`),
  `reports/day14_v3_v4_comparison.json` (SHA-256
  `165390bae6cb3cde319ee9f03e4a07fdb04345a765692821deb7b29dfa8046de`),
  `reports/day14_t2_shift_search.json` (SHA-256
  `66a224a0d3e142c3814e37ebcc8e4cd9dd33dc8b3640317eec7b2cd877347ace`),
  `runs/utility/day14_proxy_mbr_decisions.npz`, shard files under
  `runs/utility/day14_exact_shards/` (git-ignored), logs/JSONs under
  `reports/day14_logs/`.

## Approximations and honesty notes

- Exact utility storage is float32 compressed (~26 MB, per brief); observed
  official pair re-check max abs diff is 4.16e-7 and proxy reference gates
  differ by ≤2.46e-8 due to this rounding. The official scorer computes in
  float64; stored values are not bit-exact float64.
- The proxy exact-vs-contour MBR comparison is on labelled proxy cells with
  proxy-selected architecture/hyperparameters (optimistic convention as in
  all previous days); only one temperature (T=0.05/500 iters) was tested,
  and the observed exact-U gain is small (+0.009 T3, +0.012 T2 task means;
  one cell and several sessions negative). No hidden-test OCF is measurable,
  so whether v4 actually beats v3 on hidden test is unknown; v4 is generated
  locally and **not uploaded**.
- Full-data 10-seed models/calibration use all training labels; no honest
  local OCV estimate exists; validation is structural/parity gates,
  distribution sanity and row-change agreement only.
- Only idle GPUs 2–7 were used for the 6 shards (an unrelated other-user
  process appeared on GPU 2 and was left untouched), then GPU 3/4 for
  evaluation/v4. No existing artifacts were overwritten; new outputs only.
