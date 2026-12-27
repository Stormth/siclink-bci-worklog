# SiClink Day-1 report

Date: 2026-12-18 (node03). All new code is in `/work/2026/guotianhang/siclink/siclink_lab`
(git repo); `data/` and `baseline/` were not modified. No upload was performed.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Count features + cache | `counts.py` | Window 40–250 ms, edges `[40,82,124,166,208,250]` ms → 5×42 ms bins; raw per-trial counts `float32`; cache under `cache/counts/` |
| Glyph helpers | `glyphs.py` | `load_images`, crisp `(image>=128)` uint8 0/255 and float32 0/1 renderers |
| Official OCF wrapper | `ocf.py` | Imports `baseline/src/ocf/score.py` read-only via `sys.path`; auto device `cuda:0` when available; aggregation/report helpers |
| Deterministic proxy splits | `splits.py` | Seed 0; manifests under `cache/splits/` (`t1_proxy.npz`, `t2_proxy.npz`, `t3_proxy.npz`, `splits_seed0.json`) |
| Cheap template baseline | `baseline_template.py` | sqrt + per-session per-unit-bin z-score, cosine similarity, argmax + Hungarian |
| Package/validator | `submission.py` | `submission.zip` with one `submission.csv` (`sample_id,prediction`, base64 PNG mode L 64×64), full re-open validator |
| CLIs | `scripts/run_cv.py`, `scripts/check_scaffold.py`, `scripts/dryrun_submission.py` | Results saved as JSON |
| Tests | `tests/` | 15 unittest tests |

## Commands run and actual results

All Python commands used `/home/2026/guotianhang/venvs/RL/bin/python` with
`CUDA_VISIBLE_DEVICES=0`; `nvidia-smi` showed GPU 0 idle before starting.

### 1. Unit tests

```bash
cd /work/2026/guotianhang/siclink
CUDA_VISIBLE_DEVICES=0 /home/2026/guotianhang/venvs/RL/bin/python \
  -m unittest discover -s siclink_lab/tests -t . -v
```

Result: **15 tests passed** (`Ran 15 tests in 6.070s`, wall 7.3 s, cache warm).
Covered: bin edge/boundary counts, invalid pointers, all 26 cached blocks sanity,
crisp glyph rendering, OCF self-test, split invariants/determinism, T1 pooled
feature shape, cosine/Hungarian correctness vs brute force, packer/validator
roundtrip and rejection of bad headers, duplicate IDs, wrong PNG size/mode,
extra archive entry, and wrong row count.

### 2. Scaffold / counts / OCF / splits checks

```bash
CUDA_VISIBLE_DEVICES=0 /home/2026/guotianhang/venvs/RL/bin/python \
  -m siclink_lab.scripts.check_scaffold --device cuda:0
```

Saved: `reports/day1_checks.json`; wall **7.6 s**. Actual output:

```
[counts] passed=True blocks=26 test_samples={'task1': 2720, 'task2': 5496, 'task3': 21984}
[ocf] passed=True crisp=100.000000 raw=69.779051 zero=0.000000
[splits] valid=True heldout_n=340 heldout_first10=[6, 13, 20, 22, 26, 38, 39, 41, 42, 53] t1_sha256=3b826d8bd313adfb...
[t1-proxy] mice1: pseudo_features=(340, 670) finite=True
[t1-proxy] mice2: pseudo_features=(340, 390) finite=True
[submission-ids] n=30200 unique=30200 glyph_example_pic=6
```

Count sanity details verified by tests/JSON:
- 8 train blocks (each 10,992 samples / 10,992 trials; 87,936 total), 18 test blocks.
- Test samples: task1 2,720 (8 blocks × 340, 20 trials/group → 54,400 trials),
  task2 5,496 (2 × 2,748, 4 trials/group → 21,984 trials),
  task3 21,984 (8 × 2,748, 1 trial/group → 21,984 trials).
- Units: mice1 = 134, mice2 = 78; all counts `float32` with shapes
  `(10992, units, 5)` for train, `(n_trials, units, 5)` for test.
- `sum(diff(group_ptr)) == number of trials` passed for all 26 blocks.
- Cache size on disk: **394 MB** (393 MB counts + 492 KB splits), raw data not copied.

OCF self-test on first 32 pictures (official `score()`, CUDA, batch 256):
- crisp binarised predictions `(image>=128).astype(float32)`: mean **100.000000**
- raw grayscale `images/255.0`: mean **69.779051** (matches brief ~69.78)
- all-zero predictions: mean **0.000000**

### 3. Template baseline proxy CV

```bash
cd /work/2026/guotianhang/siclink
CUDA_VISIBLE_DEVICES=0 /home/2026/guotianhang/venvs/RL/bin/python \
  -m siclink_lab.scripts.run_cv --baseline template --device cuda:0 \
  --batch-size 256 --out siclink_lab/reports/cv_template.json
```

Saved: `reports/cv_template.json`, log `reports/run_cv_template.log`.
Total time **91.2 s** (setup 0.47 s; GPU scoring batch 256; ~9 s per block
including build + Hungarian + OCF scoring).

Predicted glyphs are crisp glyphs of the decoded candidate picture; targets are
the crisp true picture glyph. Mean OCF (official scorer):

| Decoding | Task | mice1 | mice2 | Task mean |
|---|---:|---:|---:|---:|
| argmax | task1 | N/A | N/A | N/A |
| argmax | task2 | 20.3749 | 16.5047 | 18.4398 |
| argmax | task3 | 14.4537 | 13.5269 | 13.9903 |
| argmax | **equal-task mean (T2,T3)** | | | **16.2150** |
| Hungarian | task1 | N/A | N/A | N/A |
| Hungarian | task2 | 20.9791 | 16.9961 | 18.9876 |
| Hungarian | task3 | 14.2708 | 13.4339 | 13.8524 |
| Hungarian | **equal-task mean (T2,T3)** | | | **16.4200** |

Exact-picture top-1 accuracy (matching decoded candidate to true target):
- argmax: T2 mice1 0.0517 (142/2748), mice2 0.0189 (52/2748);
  T3 mice1 0.0071 (78/10992), mice2 0.0039 (43/10992).
- Hungarian: T2 mice1 0.0590 (162/2748), mice2 0.0237 (65/2748);
  T3 mice1 0.0066 (72/10992), mice2 0.0024 (26/10992).
- Argmax produced duplicate predictions (about 1,233–1,430 unique of 2,748 per
  block); Hungarian always produced 2,748 unique predictions. Hungarian improved
  both T2 cells but was slightly lower in OCF on both T3 cells.

T1 cell is N/A for this baseline: the 340 held-out characters have no training
templates, so the template baseline cannot do the zero-shot T1 task. The
`equal_task_mean_evaluated` values above average T2 and T3 only; the helper
reports `equal_task_mean_all3 = null` and lists task1 as missing.

### 4. Submission packer/validator dry-run (black placeholders, no upload)

```bash
cd /work/2026/guotianhang/siclink
/home/2026/guotianhang/venvs/RL/bin/python -m siclink_lab.scripts.dryrun_submission
```

Result (wall **5.7 s**):
- Created clearly named dry-run archive
  `siclink_lab/outputs/dryrun/dryrun_submission.zip` (ignored by git, not an
  upload submission): **30,200 rows**, all IDs unique, exactly one
  `submission.csv`, zip size **92,004 bytes**.
- Validator reopened the zip, checked header `sample_id,prediction`, row count
  30,200, unique ID set matching all test blocks, base64 decoding, PNG format
  mode `L`, size 64×64, and image validity: **passed=True**.
- Validation JSON: `siclink_lab/outputs/dryrun/dryrun_validation.json`.
- No actual test prediction submission file was produced, and nothing was uploaded.

## Documented choices / edges cases

- **Count binning**: millisecond edges converted to integer samples at 30 kHz
  (`1200, 2460, 3720, 4980, 6240, 7500`); bins are half-open `[low, high)` in
  samples; spikes `<40 ms` or `>=250 ms` are ignored. Edge tests verify exact
  boundary spikes.
- **OCF wrapper**: baseline module imports top-level `src`, so the wrapper puts
  `../baseline` on `sys.path` (and clears a foreign `src` if needed). Crisp
  predictions are `float32` 0/1; targets are uint8 0/1 `(image>=128)`.
  Device defaults to `cuda:0` if PyTorch sees CUDA, else CPU.
- **T1 proxy split**: `np.random.default_rng(0).choice(2748, 340, replace=False)`
  sorted; `t1_proxy.npz` stores the 340 held-out picture indices and, per mouse,
  row indices shaped `(340, 4 sessions, 4 sorted repeats)` = all 16 trials per
  held-out picture. Helper `build_t1_pseudo_features` z-scores each session then
  averages all 16 trials per picture (340 samples), ready for future zero-shot
  models.
- **T2 proxy split**: train sessions 1–3 (12 repeats/picture); validate session 4
  groups of 4 sorted repeat rows per picture (`(2748,4)` per mouse).
- **T3 proxy split**: for each mouse/session block, sort each picture's 4
  occurrence row indices and hold out occurrence `picture_index % 4`; saved val
  list length 2,748 and train list length 8,244; verified disjoint and union =
  10,992 per block (8 blocks).
- **Template baseline**: chose `sqrt(counts)` (not Anscombe/raw) before
  per-session z-score per unit-bin. T2 session statistics are unsupervised,
  computed over all 10,992 trials of each session (including validation session
  4), then repeats are averaged; per-session templates are averaged across
  sessions 1–3. T3 session statistics are computed from the 8,244 training rows
  only and applied to held-out rows. Similarity is cosine; Hungarian uses
  `linear_sum_assignment(-S)`.

## What was not done

- Optional KRR/ridge encoding-model baseline (multi-scale pixel/glyph features →
  log counts) was **not** implemented; the template baseline and scaffold were
  completed and verified first.
- No neural-network/DDPM training, no real test-set decoding, no actual
  competition submission produced, and no upload.
- T1 proxy has no scored baseline number yet (split manifest, crisp glyph
  renderer, and pooled pseudo-feature helper are ready; a zero-shot image model
  is needed to score it).
