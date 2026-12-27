# SiClink Day-17 report — Task-1 rescue experiments: self-trained readout slot, EB template, Sinkhorn/MBR, depth-0 pilot

Date: 2026-12-22 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`.
The public 59.31 v40 predictions were used **for diagnostics only**: they were
never used as labels, training targets, template inputs, features, reranking
signals, or blend components. No existing archive (`actual_v1/v2/v3/v4`),
cache, score store, or `data/`/`baseline/` file was modified, and **nothing was
uploaded**. No new submission archive was built.

## Headline results (diagnostic vs 59.31 v40 T1 pseudo-reference, 2,720 rows)

| Intervention / decode (global recipe, both mice/all 8 blocks) | Agreement | Pseudo-OCF | Δ agr. vs baseline | Δ OCF vs baseline |
|---|---:|---:|---:|---:|
| **Reproduced v3 baseline**: `zrow(KRR)+2.5·zrow(CNN)` → zrow → Hungarian | **2509/2720 = 92.24%** | **94.3899** | — | — |
| Decode-only: same fused score, **Hungarian without final zrow** (= Sinkhorn+Hungarian any T) | 2528/2720 = 92.94% | 94.8419 | +19 | +0.4520 |
| Decode-only: raw fused, **Sinkhorn pure MBR T=0.05** | 2522/2720 = 92.72% | 94.7732 | +13 | +0.3833 |
| Decode-only: zrow fused, Sinkhorn pure MBR T=0.02 (best zrow grid) | 2516/2720 = 92.50% | 94.6408 | +7 | +0.2509 |
| **Self-trained T1 slot** (T=1.5 posterior, current-slot init, 10-seed avg) + KRR, raw-fused Hungarian | 2543/2720 = 93.49% | 95.2602 | +34 | +0.8703 |
| Same slot, tuned T=0.1 posterior, raw-fused Hungarian | 2544/2720 = 93.53% | 95.2765 | +35 | +0.8866 |
| Self-trained slot **CNN-only** (T=1.5 current, raw CNN Hungarian) | 2404/2720 = 88.38% | 91.3638 | +20 vs CNN-only baseline 2384 | +0.5693 |
| **Cross-session EB template** λ=0.25 (mice2-targeted, applied to both) + raw-fused Sinkhorn MBR T=0.05 | **2600/2720 = 95.59%** | **97.0053** | **+91** | **+2.6154** |
| Depth-0 single-seed pilot (fused raw Hungarian) | 2381/2720 = 87.54% | 90.9097 | — | worse than depth-2 seed0 2424/91.9596 |
| Depth-2 single-seed control (same pipeline) | 2424/2720 = 89.12% | 91.9596 | — | — |

**Important honesty flag on the EB row:** a labeled held-out-picture proxy check
(`reports/day17_eb_proxy.json`) shows the strong λ=0.25 shrinkage **hurts real
proxy OCF sharply** (mice1 raw-Hungarian 79.03 → 69.96; mice2 54.80 → 46.02).
The large 59.31-reference gain is therefore **not validated against true held-out
labels and may substantially be overfitting to the 59.31 pseudo-reference**.
Details and the reasoning caveat are in §3. The self-trained slot and raw-Hungarian
decode are modest but positive and did not show such a reversal.

---

## What was implemented

| File | Purpose |
|---|---|
| `day17.py` | Reusable Day-17 layer: exact 340×340 official-OCF candidate-render utility builder/loader (`U[pred, ref]`); 59.31 T1 reference resolution (diagnostic only); v3 T1 block score/calibration reconstruction from existing caches/counts; Sinkhorn/MAP/MBR decode helper; T1 agreement/pseudo-OCF evaluator; seed feature cache + self-trained readout-slot wrapper over Day-8 `t2_adapt`; cross-session EB template + shrinkage helpers; JSON utilities. |
| `scripts/build_t1_candidate_utility.py` | Builds `runs/day17/t1_candidates_340_exact.npz` (new artifact; 115,600 ordered official-OCF pairs on the Day-10 340 candidate renders). |
| `scripts/run_day17.py` | Stages `baseline`, `decode`, `selftrain`, `eb` (or `all`) writing `reports/day17_baseline.json`, `day17_decode_grid.json`, `day17_selftrain.json`, `day17_eb.json`. |
| `scripts/save_day17_candidates.py` | Saves best globally-consistent EB λ=0.25 candidate columns/fused scores to `runs/day17/best_eb_lam0.25_candidates.npz` and summary/transitions to `reports/day17_best_candidate_summary.json`. |
| `scripts/run_day17_eb_proxy.py` | Labeled T1 held-out-picture proxy validation of the cross-session EB template (340 held-out pictures × 4 sessions, exact heldout utility) → `reports/day17_eb_proxy.json`. |
| `scripts/run_day17_depth0.py` | Conditional depth-0 encoder pilot: trains 1 full-data seed/mouse (`n_res_blocks=0`, same fixed target transforms/recipe) and evaluates against depth-2 seed0 control → `reports/day17_depth0.json`. |
| `cnn.py`, `actual_inference.py` | Backward-compatible support for `n_res_blocks` in `GlyphEncoder.config_dict()` and checkpoint loading (`cfg.get("n_res_blocks", 2)`; existing checkpoints unchanged). |
| `tests/test_day17.py` | 16 new tests: template exclusion/fallback/validation, shrinkage, Sinkhorn/MBR orientation & identity-utility behavior, synthetic metric evaluation, slot init mean/current, depth-0 config round-trip, cached utility properties, and committed-report/artifact gates. |

### Commands (run from `/work/2026/guotianhang/siclink`)

`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`; idle GPUs 2–7 only (`CUDA_VISIBLE_DEVICES=2..7`,
`--device cuda:0`).

```bash
# 0. Exact 340x340 official-OCF utility for the 340 T1 candidate renders (103.1 s GPU 2)
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.build_t1_candidate_utility \
  --device cuda:0 --out siclink_lab/runs/day17/t1_candidates_340_exact.npz \
  > siclink_lab/reports/day17_logs/build_t1_candidate_utility.log 2>&1

# 0a. Baseline reconstruction + gates (few s)
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.run_day17 --stage baseline \
  --device cuda:0 > siclink_lab/reports/day17_logs/run_baseline.log 2>&1

# 0b. Decode grid (Hungarian/MAP/MBR, zrow/raw, T grid incl. 1.5, 46.4 s GPU 2)
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.run_day17 --stage decode \
  --device cuda:0 > siclink_lab/reports/day17_logs/run_decode.log 2>&1

# 1. Self-trained readout slot, exact recipe T=1.5 current+mean init + shared slot (663.7 s GPU 4)
CUDA_VISIBLE_DEVICES=4 $PY -m siclink_lab.scripts.run_day17 --stage selftrain \
  --device cuda:0 --selftrain-temperatures 1.5 --init-modes current mean \
  > siclink_lab/reports/day17_logs/run_selftrain_T1.5.log 2>&1

# 1b. Self-training posterior T grid (0.1/0.25/0.5, current init only) in parallel GPUs 5/6/7
for spec in "0.1 5" "0.25 6" "0.5 7"; do set -- $spec; T=$1; G=$2; \
  CUDA_VISIBLE_DEVICES=$G $PY -m siclink_lab.scripts.run_day17 --stage selftrain \
    --device cuda:0 --selftrain-temperatures $T --init-modes current --skip-shared \
    --selftrain-out siclink_lab/reports/day17_logs/selftrain_T${T}.json \
    > siclink_lab/reports/day17_logs/run_selftrain_T${T}.log 2>&1 & done; wait

# 2. Cross-session EB template λ grid + optional one assignment iteration (164.1 s GPU 3)
CUDA_VISIBLE_DEVICES=3 $PY -m siclink_lab.scripts.run_day17 --stage eb \
  --device cuda:0 > siclink_lab/reports/day17_logs/run_eb.log 2>&1

# 2b. Labeled T1 proxy validation of the EB template (64.6 s GPU 2)
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.run_day17_eb_proxy \
  --device cuda:0 > siclink_lab/reports/day17_logs/run_eb_proxy.log 2>&1

# 2c. Save best globally-consistent EB candidate artifact (7.0 s GPU 2)
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.save_day17_candidates \
  --device cuda:0 > siclink_lab/reports/day17_logs/save_candidates.log 2>&1

# 3. Conditional depth-0 pilot: train 1 seed/mouse in parallel GPUs 2/3 (~110 s each)
for spec in "mice1 2" "mice2 3"; do set -- $spec; M=$1; G=$2; \
  CUDA_VISIBLE_DEVICES=$G $PY -m siclink_lab.scripts.run_day17_depth0 \
    --stage train --mice $M --device cuda:0 \
    > siclink_lab/reports/day17_logs/depth0_train_${M}.log 2>&1 & done; wait
CUDA_VISIBLE_DEVICES=2 $PY -m siclink_lab.scripts.run_day17_depth0 \
  --stage eval --device cuda:0 > siclink_lab/reports/day17_logs/depth0_eval.log 2>&1
```

---

## 0. Reproduction of the v3 baseline (gates all passed)

`reports/day17_baseline.json`: reconstructed from existing v3 caches
(`runs/final_v3/actual_cache/{cnn_t1_candidates,krr_t1_full}_*.npz`), Day-6
proxy calibration params with actual `n=20` rescale, counts5/counts6 test
caches, `zrow(KRR)+2.5·zrow(calibrated CNN)`, `zrow` + 340×340 Hungarian.
Exact candidate utility `U[pred,ref]` = official OCF on Day-10 `images_bin`.

- Overall: **2509/2720 = 92.24%**, pseudo-OCF **94.3899** (gate passed).
- All 8 block columns match the v3 archive candidate decodes (archive gate
  passed) and match Day-16 per-block pseudo-OCF/agreement exactly (max block
  OCF diff < 1e-9, agreement counts identical).
- Per mouse: mice1 1315/1360 = 96.69%, OCF 97.8616; mice2 1194/1360 = 87.79%,
  OCF 90.9182.

| T1 block | agr/340 | agr % | pseudo-OCF |
|---|---:|---:|---:|
| mice1/session1 | 334 | 98.24% | 99.2994 |
| mice1/session2 | 338 | 99.41% | 99.7732 |
| mice1/session3 | 307 | 90.29% | 93.0959 |
| mice1/session4 | 336 | 98.82% | 99.2779 |
| mice2/session1 | 264 | 77.65% | 82.9303 |
| mice2/session2 | 329 | 96.76% | 98.0226 |
| mice2/session3 | 283 | 83.24% | 87.6583 |
| mice2/session4 | 318 | 93.53% | 95.0615 |

### 0b. Decode-only experiments (`reports/day17_decode_grid.json`, 46.4 s)

The candidate exact utility was built for the 340 candidate renders (115,600
ordered pairs, 103.1 s at ~1,122 pairs/s on GPU 2; diagonal exactly 100,
asymmetric off-diagonal 100%, min 0.5493, max 88.2945).

Key decode findings on the **current fused scores**:

- **Removing the final `zrow` before Hungarian** (`hungarian_decode(fused)` on
  `zrow(KRR)+2.5·zrow(CNN)`) improves 2509/94.3899 → **2528/94.8419**
  (+19 rows, +0.4520 OCF). Reason: row z-scoring rescales rows differently,
  changing the global permutation objective. Sinkhorn+Hungarian on
  `fused/T` gives exactly this same decision for every T (row/column potentials
  are assignment-invariant).
- `zrow(fused)` + Sinkhorn pure MBR: best on the T grid is T=0.02 at
  **2516/94.6408**; T=0.05 2489/94.0460; T=0.25 1650/72.18; T=1.5 collapses to
  **61/2720, OCF 22.67**. MAP follows a similar curve (best T=0.02 2512/94.54;
  T=1.5 1171/55.62). On our row-standardized fused score, a temperature around
  1.5 is far too flat.
- Raw fused (`fused/T`, no final zrow) + pure MBR: best T=0.05 gives
  **2522/94.7732** (MAP 2519/94.6485, MBR slightly better); T=1.5 pure MBR
  collapses to 900/51.24. Raw-fused Hungarian is 2528/94.8419.
- Standalone calibrated CNN raw likelihood `/T`: best around T=1.5, pure MBR
  **2412/91.5914** (MAP 2412/91.5714; Sinkhorn/Hungarian raw 2384/90.7945),
  versus zrow CNN Hungarian 2357/90.1880. This is the one place where T=1.5 is
  the natural scale (raw CNN likelihood row std ~55–107); it confirms the
  reference's `ll/T`, T=1.5 refers to a raw likelihood scale, not our
  row-standardized fused score. KRR alone: zrow Hungarian 1942/78.37, raw
  Hungarian 1960/78.80.
- **Decode isolation conclusion:** best cheap decode is raw-fused Hungarian
  (2528/94.8419) or raw-fused pure MBR T=0.05 (2522/94.7732). Pure MBR vs MAP is
  close; MBR slightly better at raw T=0.05, flat at raw CNN T=1.5. No decoder
  change alone approaches the headline EB diagnostic, and all gains remain
  pseudo-reference diagnostics.

---

## 1. Self-trained Task-1 readout slot (`reports/day17_selftrain.json`)

### Setup (label-free; 10-seed ensemble)

- Features: exact mean±1px 9-shift TTA backbone features of the 340 candidate
  gray images for all 10 final-v2 seeds/mouse; readout reconstruction matches
  cached `cnn_t1_candidates` to max abs diff **4.05e-7** (gate passed).
- For each T1 block (mouse/session), Sinkhorn posterior `P` on
  `zrow(fused)/T` (fusion `zrow(KRR)+2.5·zrow(CNN)`), soft targets
  `t_c = Σ_r P[r,c] y_r / Σ_r P[r,c]`; `y` is the observed 20-trial z-space
  mean; no labels/reference used.
- New readout slot (`dC,dM,gain,bias` only; backbone/shared C/M/T frozen) trained
  per seed with `t2_adapt.train_slot_from_soft_targets`: **200 epochs, batch
  256, lr 1e-3 OneCycle, L2 pull 30** on `dC,dM` (same machinery as Day-8 T2).
  Per-seed slots averaged into a 10-seed ensemble prediction, then scored with
  the frozen Day-6 actual calibration params and fused with KRR (α=2.5).
- Initialisation variants: `current` = the block's own session slot (round-0
  identity with baseline); `mean` = mean of the 4 trained session slots (T2
  convention). Shared variant: one slot per mouse trained on pooled soft
  targets of all 4 blocks (4×340 candidate examples; treats per-session
  z-spaces as comparable, like EB cross-session average), `mean` init.

### Results (global per configuration; T=1.5 recipe unless noted)

| Slot variant / decode | Agreement | Pseudo-OCF | mice1 agr/OCF | mice2 agr/OCF |
|---|---:|---:|---:|---:|
| Baseline raw-fused Hungarian (decode-only reference) | 2528 | 94.8419 | 1332 / 98.7255 | 1196 / 90.9584 |
| **T=1.5, current init, fused raw-Hungarian** | **2543** | **95.2602** | 1334 / 98.8300 | 1209 / 91.6900 |
| T=1.5 current, fused zrow-Hungarian | 2538 | 95.1854 | — | — |
| T=1.5 current, fused raw MBR T=0.05 | 2531 | 94.9818 | — | — |
| T=1.5 current, **CNN-only raw-Hungarian** | 2404 | 91.3638 | — | — |
| T=1.5 current, CNN-only raw MBR T=1.5 | 2400 | 91.3201 | — | — |
| T=1.5 **mean** init, fused raw-Hungarian | 2512 | 94.4304 | — | — |
| T=1.5 **shared** slot, fused raw-Hungarian | 2507 | 94.2879 | — | — |
| T=1.5 shared, fused raw MBR T=0.05 | 2527 | 94.8979 | — | — |
| T=0.1 current, fused raw-Hungarian | 2544 | 95.2765 | 1338 / 99.041 | 1206 / 91.512 |
| T=0.25 current, fused raw-Hungarian | 2540 | 95.1708 | 1334 / 98.83 | 1206 / 91.512 |
| T=0.5 current, fused raw-Hungarian | 2538 | 95.1386 | 1334 / 98.83 | 1204 / 91.447 |

- Posterior diagnostics at T=1.5 are almost uniform (entropy ~5.68–5.71 vs
  `log 340 = 5.829`, row max 0.009–0.015; Sinkhorn converged in 7–9 iters);
  lower T (0.1/0.25/0.5) sharpens the posterior but gives nearly the same
  global result (2544/95.2765 at T=0.1). The exact T=1.5 recipe is already at
  2543/95.2602.
- Slot training MSE ~0.008–0.017; `dC_norm2` ~0 (L2 pull dominates), `mu` moved
  ~42–64% from cached predictions (relative L2).
- **Verdict:** self-training gives a small consistent gain over its own decode
  baseline (+15 rows / +0.418 OCF over raw-fused Hungarian; +34 rows / +0.870
  OCF over v3 zrow baseline) and improves CNN-only raw Hungarian by +20 rows /
  +0.569 OCF (2384 → 2404). Current-session init clearly beats mean init
  (2543 vs 2512) and per-block slots beat a shared slot (2543 vs 2507). It is a
  modest real-looking adaptation, not the big rescue.

---

## 2. Cross-session empirical-Bayes template (`reports/day17_eb.json`)

### Implementation (label-free)

For each block (mouse, session b), candidate c: template = mean of observed
z-space responses in the **other 3 blocks of the same mouse** of the rows
assigned to c by our own current v3 decode (Hungarian on zrow-fused; 59.31
never used). `mu_eb[c] = (1-λ)·mu_cnn[c] + λ·template[c]`; frozen Day-6
calibration, fuse with KRR α=2.5, decode with raw-fused Hungarian, zrow-fused
Hungarian, raw-fused Sinkhorn pure MBR T=0.05, or zrow-fused pure MBR T=0.02.
Template counts are 3 for every candidate in every block (all assignments are
345 permutations; template diagnostics in JSON).

λ grid at iter 0 (global λ same for both mice/all blocks):

| λ | raw-MBR T=.05 agr / OCF | raw-Hungarian agr / OCF | zrow-Hungarian agr / OCF | zrow-MBR T=.02 agr / OCF |
|---:|---:|---:|---:|---:|
| 0 | 2522 / 94.7732 | 2528 / 94.8419 | 2509 / 94.3899 | 2516 / 94.6408 |
| 0.05 | 2553 / 95.5719 | 2550 / 95.4139 | 2550 / 95.4139 | 2549 / 95.5249 |
| 0.10 | 2585 / 96.4361 | 2580 / 96.2744 | 2568 / 95.8738 | 2582 / 96.3830 |
| 0.15 | 2589 / 96.6605 | 2582 / 96.5238 | 2582 / 96.5238 | 2581 / 96.4603 |
| 0.20 | 2594 / 96.8745 | 2592 / 96.7197 | 2587 / 96.5809 | 2590 / 96.7517 |
| **0.25** | **2600 / 97.0053** | 2594 / 96.8029 | 2597 / 96.9092 | 2593 / 96.8420 |
| 0.30 | 2594 / 96.9042 | 2595 / 96.9081 | 2595 / 96.9081 | 2588 / 96.7380 |
| 0.40 | 2578 / 96.5532 | 2578 / 96.5990 | 2578 / 96.5891 | 2573 / 96.4403 |
| 0.50 | 2551 / 95.7955 | 2539 / 95.4598 | 2539 / 95.4598 | 2549 / 95.7276 |
| 0.75 | 2461 / 93.4514 | 2461 / 93.3636 | 2461 / 93.3636 | 2462 / 93.5367 |
| 1.00 | 2357 / 90.5947 | 2357 / 90.5355 | 2357 / 90.5407 | 2359 / 90.7299 |

Best global diagnostic λ=0.25, raw-fused Sinkhorn pure MBR T=0.05:
**2600/2720 = 95.59%, pseudo-OCF 97.0053** (+91 rows / +2.6154 OCF vs v3
baseline; +72 rows / +2.1634 OCF vs decode-only raw-Hungarian). Per mouse:
mice1 1340/1360, OCF 99.1669 (+25 rows/+1.3053 OCF vs baseline; raw-Hungarian
baseline 1332/98.7255 → +8/+0.4414); mice2 1260/1360, OCF 94.8436
(+66 rows/+3.9254 vs baseline; raw-H baseline 1196/90.9584 → +64/+3.8852).
It improves **mice1 too**, not only mice2.

Per-block agreement / pseudo-OCF for λ=0.25 raw-MBR vs v3 baseline:

| Block | baseline agr/OCF | EB λ=.25 raw-MBR agr/OCF | Δ agr |
|---|---:|---:|---:|
| mice1/s1 | 334 / 99.2994 | 338 / 99.7732 | +4 |
| mice1/s2 | 338 / 99.7732 | 340 / 100.0000 | +2 |
| mice1/s3 | 307 / 93.0959 | 328 / 97.8435 | +21 |
| mice1/s4 | 336 / 99.2779 | 334 / 99.0511 | −2 |
| mice2/s1 | 264 / 82.9303 | 292 / 89.6693 | +28 |
| mice2/s2 | 329 / 98.0226 | 328 / 98.0911 | −1 |
| mice2/s3 | 283 / 87.6583 | 314 / 94.8163 | +31 |
| mice2/s4 | 318 / 95.0615 | 326 / 96.7979 | +8 |

Transitions vs v3 baseline (`reports/day17_best_candidate_summary.json`):
fixed 108 baseline-wrong rows, broke 17 baseline-right rows (net +91), both
agree 2492, both disagree 103. By mouse: mice1 fixed 31 / broke 6; mice2 fixed
77 / broke 11. The 6/8 improving blocks and large gains in the weakest blocks
(s1/s3) are exactly where cross-session averaging of the same character's
response should denoise single-session predictions.

Optional one assignment iteration (update assignments to our own raw-fused
Hungarian decode, rebuild template, re-decode): λ=0.2 raw-Hungarian reaches
2600/96.9672 (raw-MBR 2600/96.9348), λ=0.3 raw-MBR 2597/96.9639 — same count,
no OCF improvement over iter-0 λ=.25 (2600/97.0053). Iteration is not needed.

### Labeled T1 held-out-picture proxy validation — overfitting flag

`reports/day17_eb_proxy.json` (64.6 s): using the existing Day-3/6 T1 proxy
split (340 held-out pictures × 4 sessions, exact `task1_heldout340_exact`
utility, labels only for evaluation) with deterministic per-session KRR refit
and cached calibrated CNN inputs, the same cross-session template method
(other 3 sessions' rows assigned to the candidate by our own zrow-Hungarian
decode):

| Proxy cell / decode | Baseline | λ=0.05 | λ=0.25 | λ=1.0 |
|---|---:|---:|---:|---:|
| mice1 raw-Hungarian OCF (agr) | 79.0255 (.7397) | 79.9095 (.7507) | **69.9571 (.6294)** | 38.8254 (.2662) |
| mice1 raw-MBR T=.05 OCF (agr) | 79.6881 (.7485) | 80.5771 (.7581) | 70.0449 (.6301) | 38.6628 (.2647) |
| mice2 raw-Hungarian OCF (agr) | 54.7990 (.4537) | 54.6204 (.4507) | **46.0200 (.3485)** | 25.6150 (.1162) |
| mice2 raw-MBR T=.05 OCF (agr) | 55.9517 (.4676) | 55.6961 (.4640) | 46.4319 (.3529) | 25.8298 (.1184) |

- On true held-out proxy labels, strong shrinkage **hurts badly** for both
  mice (λ=.25 costs ~9 OCF in both cells; agreement drops 11–17 points).
  λ=.05 slightly helps mice1 (+0.88 raw-H) but slightly hurts mice2
  (−0.18 raw-H, −0.26 raw-MBR).
- **Caveat / flag:** on the actual hidden blocks, our single-session decode
  agreement with 59.31 is high (77–99% per block) whereas the proxy single
  session has only 4 trials per held-out picture and much noisier assignments
  (proxy single-session OCF 78.9/55.4; hidden blocks have 20 trials/sample and
  much higher apparent accuracy). So the proxy is harsher than the actual test
  setting, but it is the only true-label check available and it gives **no
  support for λ=0.25**. The huge λ=.25 gain against the 59.31 pseudo-reference
  is therefore consistent with partially aligning to 59.31's systematic
  errors/permutation rather than a validated accuracy gain. **Do not build
  λ=0.25 EB into a submission based on this diagnostic alone.** If pursued, use
  a much smaller λ and first validate on a more faithful proxy (e.g. 20-trial
  held-out blocks or nested cross-fitting), or use it only as a diagnostic
  ensemble signal.
- Saved promising-but-flagged artifact (new path, no archive):
  `runs/day17/best_eb_lam0.25_candidates.npz` (SHA-256 recorded in
  `reports/day17_best_candidate_summary.json`) with per-block candidate columns
  for raw-MBR T=.05 and raw-Hungarian, fused scores, CNN-EB scores, sample IDs.
  It is **not** packed/uploaded and remains diagnostic.

---

## 3. Conditional depth-0 T1 encoder pilot (`reports/day17_depth0.json`)

Trained 1 seed/mouse depth-0 (`n_res_blocks=0`, no residual blocks) with the
same full-data recipe/fixed Day-6 target transforms as v3 (90 epochs; mice1
101.3 s, mice2 107.4 s on GPUs 2/3 in parallel). Evaluated with frozen Day-6
per-session calibration (no refit; target stats/coordinates identical).
Depth-2 seed-0 was evaluated through the identical pipeline as control.

| Model | train final MSE | fused raw-H agr / OCF | fused zrow-H agr / OCF | fused raw-MBR T=.05 | CNN raw-H | CNN raw-MBR T=1.5 |
|---|---:|---:|---:|---:|---:|---:|
| depth-0 seed0 mice1/mice2 | .9320 / .9085 | 2381 / 90.9097 (m1 1277, m2 1104) | 2379 / 90.8214 | 2402 / 91.4487 | 2178 / 84.8383 | 2191 / 85.3243 |
| depth-2 seed0 | — | 2424 / 91.9596 (m1 1305, m2 1119) | 2421 / 91.9025 | 2444 / 92.6425 | 2267 / 87.3522 | 2299 / 88.3270 |
| v3 depth-2 10-seed baseline | — | 2528 / 94.8419 (raw H) | 2509 / 94.3899 | 2522 / 94.7732 | 2384 / 90.7945 | 2412 / 91.5914 |

- Depth-0 single seed is **worse** than depth-2 single seed on every metric
  (e.g. fused raw-H 2381 vs 2424, −0.96 OCF; mice1 95.51 vs 97.17) despite a
  similar training MSE; seed ensembling (1 seed → 10 seeds: depth2 raw-H 2424
  → 2528) matters much more than depth in this pilot.
- **Decision:** negative pilot; did not extend to 10 seeds (no time spent on a
  clearly non-promising direction). Checkpoints are under
  `runs/day17/depth0/checkpoints/` (git-ignored). No calibration refit was
  needed/attempted because the pilot did not beat the frozen-calibration
  depth-2 control.

---

## Verdict — which T1 interventions helped (diagnostics only)

1. **Decode-only (cheap, safe, validated direction):** dropping the final
   `zrow` before Task-1 Hungarian (or equivalently Sinkhorn+Hungarian on the raw
   fused score) improves 2509/94.3899 → **2528/94.8419** (+19/+0.4520). Raw-fused
   Sinkhorn pure MBR T=0.05 is 2522/94.7732 (+13/+0.3833). This is a genuine
   decode/permutation-objective fix, not a model change.
2. **Self-trained Task-1 readout slot (positive, modest):** exact recipe
   T=1.5 current-slot init + 10-seed average + KRR gives 2543/95.2602
   (+34/+0.8703 vs baseline; +15/+0.4183 vs decode-only raw-H); tuned T=0.1
   gives 2544/95.2765. CNN-only improves +20 rows/+0.569 OCF. Per-block slots
   beat shared slots; current-session init beats mean init. No big rescue, but
   consistent and label-free.
3. **Cross-session EB template (large reference diagnostic, but flagged):**
   λ=.25 yields 2600/97.0053 (+91/+2.6154 vs baseline, +72/+2.1634 vs raw-H),
   improving 6/8 blocks and both mice. **However** strong λ hurts true held-out
   proxy labels sharply (≈−9 OCF); only tiny λ=.05 is roughly neutral/slightly
   helpful on mice1 proxy. Do **not** treat the λ=.25 result as a validated
   accuracy gain; flag as possible 59.31-reference alignment/overfitting and
   require real-label validation before building anything.
4. **Depth-0 encoder pilot (negative):** worse than depth-2 seed0; not extended.
5. **What to build next (if continuing):**
   - First, validate any T1 change on a *true-label* 20-trial-like proxy (e.g.
   held-out blocks with repeat count matched to hidden test, or a cross-fitted
   20-trial proxy) instead of selecting λ on 59.31 predictions.
   - If a validated T1 improvement is found, combine the safe decode fix
     (no final zrow / raw-fused MBR T≈0.05) + self-trained per-session slot
     with current-session init (Tunable posterior T≈0.1–1.5), and consider a
     small, proxy-validated EB λ (≤0.05) only if supported.
   - Test combining EB with self-training and using the raw-fused decode for
     assignment iteration only after proxy validation; consider serving
     multi-session pooled T1 statistics in a way the hidden setting matches.
   - The raw calibrated CNN likelihood T=1.5 check supports the reference's
     `ll/T` interpretation; future scoring could also evaluate raw calibrated
     likelihood fusion (Day-15 direction) for T1, not only fused zrow scores.

## Artifacts, tests, honesty notes

- New reports: `reports/day17_baseline.json`, `day17_decode_grid.json`,
  `day17_selftrain.json`, `day17_eb.json`, `day17_eb_proxy.json`,
  `day17_depth0.json`, `day17_best_candidate_summary.json`;
  logs/shard JSONs under `reports/day17_logs/`; `reports/DAY17.md`.
- New git-ignored runtime artifacts: `runs/day17/t1_candidates_340_exact.npz`
  (exact 340×340 candidate utility), `runs/day17/seed_features/*.pt`,
  `runs/day17/depth0/checkpoints/*.pt`,
  `runs/day17/best_eb_lam0.25_candidates.npz`.
- Tests: **192 tests pass in 80.582 s** (`reports/day17_logs/tests_all.log`):
  176 prior tests + **16 new Day-17 tests** (`tests/test_day17.py`), including
  report gates and the proxy overfitting-flag gate.
- **Honesty caveats:** all pinned numbers are diagnostics against another
  model's predictions (59.31 v40), not ground truth; "pseudo-OCF" is inflated
  relative to actual LB and is only an A/B signal. The 340×340 candidate
  utility uses official OCF on our Day-10 candidate renders (correct orientation
  `U[pred,ref]`, asymmetric). EB λ selection and any decode selection against
  59.31 is diagnostic-only optimistic selection; the labeled proxy check
  explicitly warns the large EB gain may not transfer. Nothing was uploaded; no
  submission archive was created or modified.
