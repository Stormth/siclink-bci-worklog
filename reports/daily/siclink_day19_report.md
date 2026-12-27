# SiClink Day-19 report — open63 Round 10.4/11 dependency audit and reproduction attempt

Date: 2026-12-24 (node03). Work dir: `/work/2026/guotianhang/siclink/siclink_lab`.
Nothing was uploaded. Existing models, outputs, caches, and assets were not modified.

## Executive answer

**Prior-round trained weights and caches are required; they are not present anywhere in the open63 release,
and they cannot be regenerated inside the 90–120 minute time box.** The code bundle has no model weights,
posteriors, embeddings, or caches: scanning
`assets/63_open_solution/extracted` finds only `.py` files, `README.md`, `LICENSE_APACHE2.txt`,
`predictions_index.csv`, and `own_pixels.npz` (zero `.pt/.pth/.ckpt/.npy/.pkl/.bin/.safetensors/.json` files).
`predictions_index.csv` + `own_pixels.npz` contain only final decoded `uint8 64x64` test images, not logits,
posteriors, OOF likelihoods, or embeddings, so they cannot reconstruct any missing artifact.

What we actually executed (real, on GPU 4):

1. Built the separate remapped tree `/work/2026/guotianhang/siclink/open63_repro/` (copy of all 138 scripts;
   `/data/siclink` is not creatable — permission denied). All four Round 10.4/11 target scripts import cleanly
   (3.22 s), including `from src.ocf.score import score` after mapping the participant package to
   `/work/.../baseline`.
2. Exported the exact directed 2748×2748 OCF matrix `work/cache/ocf_exact_dir_2748.npy` from our Day-14
   verified utility `siclink_lab/runs/utility/pictures2748_exact.npz['U']`. Its orientation and statistics match
   `build_ocf_exact_dir.py` exactly: 64 random ordered pairs vs official scorer have `max_abs_err = 0.0`;
   mean `11.7752`, mean `|O-O^T| = 1.1175`, diagonal `100.0`. This saves 72.7 min of GPU time.
3. Ran a real zero-retrain component of Round 11.0:
   `python src/exp_r11_0_zero_retrain_high_leverage.py --parts unit` succeeded in 5.16 s wall:
   **`[UNIT TEST PASS] Weighted Woodbury LOO-Ridge: max|bf_err|=2.09e-07, max|H_jj^LOO|=4.68e-08`**
   (output `reports/day19_logs/r11_0_unit_summary.json`). This exercised remapped data paths, the official
   scorer import, and the exact generalized weighted Woodbury LOO implementation.
4. Ran the Round 10.4 target `src/exp_r10_t3_v10_neuroclip_unet.py` far enough to validate data loading and
   remapping; it stops at the first missing prerequisite:
   `FileNotFoundError: open63_repro/work/cache/cluster_protos/stage_64.npz`. No trained model was available to
   continue past that point, and we did not start the multi-hour training pipeline.
5. Confirmed the public 63.04 base archive is available bit-exactly:
   `siclink_lab/outputs/actual_open63/kaggle_submission.zip` SHA-256
   `bf6fb19690143cbe2a0d8ebc683f5cf4e5e289d95241a752a41b19cca68ae2e6` equals
   `assets/63_open_solution/rebuilt/kaggle_submission.zip`, and its decoded 30,200-row pixel SHA-256 is
   `b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61` (expected open63 hash).

**Round 10.4 / 11 are not feasible to reproduce end-to-end today.** They are feasible on node03 with ~20–35
GPU-hours (Task-3 Round 10.4) or ~35–50 GPU-hours (Round 11.0 including Task-2 Part B) of sequential compute,
parallelisable across the idle RTX 4090D GPUs, but only after training the missing prior-round suite.

## Path remapping / environment

- `/data` does not exist and cannot be created (`mkdir: cannot create directory '/data': Permission denied`).
  Symlinking `/data/siclink` is therefore impossible for user `guotianhang`.
- Created `/work/2026/guotianhang/siclink/open63_repro/` with copied `src/*.py`; rewrote 147 occurrences across
  84 scripts:
  - `/data/siclink/raw_data/participant_package_en/participant_package_en` → `/work/.../baseline`
  - `/data/siclink/raw_data/siclink_chinese_character_decoding_dataset` → `/work/.../data`
  - `/data/siclink/work` → `/work/.../open63_repro/work`
  - `/data/siclink/external_public` → `/work/.../open63_repro/external_public`
- Our `/work/.../data` layout matches `catalog.json` + `train/pictures.npz` + `train/mice{1,2}/session*.npz`
  + `test/task*/mice*/session*.npz` exactly, so no data conversion was needed.
- Four packaging scripts retain unrelated `/data/siclink` literals; they are not imported by the audit targets.
- `torchvision` is not installed in the venv, but it is imported only by the unrelated
  `exp_r9_pretrained_fev_probe.py`; the transitive closure of all four target scripts has no missing local or
  installed external module (`src` resolves via `baseline/`). Full audit JSON:
  `reports/day19_dependency_audit.json`.

## Dependency audit — target scripts and required artifacts

Status is for the remapped tree `/work/.../open63_repro/`; source asset paths never written. Costs are quoted
from `experiment_ledger_2026_W51.md` where available (marked “est.” otherwise). “Missing” means the whole
artifact group is absent; only representative files are counted in `reports/day19_dependency_audit.json`.

### Round 10.4 target: `exp_r10_t3_v10_neuroclip_unet.py`

| Required path (under `open63_repro/work/...` unless absolute) | Exists? | Producing script | Ledger cost / notes |
|---|---|---|---|
| raw data `/work/.../data/{catalog.json,train,test}` | yes (10/10 sampled) | competition dataset in repo | 0 |
| official scorer `/work/.../baseline/src/ocf/score.py` | yes | repo baseline | 0 |
| `cache/ocf_exact_dir_2748.npy` | **yes, exported today** | Day-14 utility export (or `build_ocf_exact_dir.py`) | 0 min today; 72.7 min / 2.1–3.95 GB if rebuilt |
| `cache/cluster_protos/stage_{64,128,256}.npz` | no (0/3) | `phase1a_cluster_protos.py --stages 64,128,256` | 56.3 min / <2.2 GB (ledger; its benchmark still loads prod_v5 OOFs, so patch or run after v5) |
| `cache/train_{mice1,mice2}_rc12_{anscombe,pow75}.npz`, `train_fine24_{mice1,mice2}.npz` | no (0/6) | `siclink_core` / `neural_decoder` loaders | seconds–minutes, no weights; auto-generated |
| `prod_v5/{mice1,mice2}/...` (A1–A5, KRR_v5, C_v5; OOF T3, `t3_cal_seed_*`, `t3_shifts.npy`, full models) | no (0/22 sampled) | `prod_train_v5.py` + `prod_task3_v5.py` | ~7.5 h / 1.8–3.8 GB (ledger, whole v5 suite) |
| `prod_v6/...` (`D_white_gated_v6` OOF T3; `A1_v6_eocf`/`A5_v6_eocf`/`V6_CrossMouse` T3 ckpts, `full_shifts.npy`, `t3_cal_seed_{0,1}.pt`, T2 metadata) | no (0/20 sampled) | `prod_train_v6.py` (+ `--parts recalib_t2`) | 268.2 min + 7.1 min / <2.2 GB |
| `prod_v7/fk1/t3_mg49_oof_cache/{mice1,mice2}/{7 views}_mg49_multi.npz` | no (0/14) | `exp_r7_fk1a_t3_mg49_and_rankr.py` (FK1.1) | 23.2 min / ~1.5 GB after v5/v6 exist |
| `prod_v7/fk2/fcn19_b00_loso_s{1..4}.pt` | no (0/4) | `exp_r7_fk2_spatial_ocf_synth.py` | 195.2 min for 2 variants (ledger); one `fcn19_b00` variant est. ~half |
| `prod_v7/t3_day6_v7/t3_v7_mg49_ll_ens_{mice1,mice2}_s{1..4}.npy` | no (0/8) | `prod_task3_v7_mg49_fk2.py --mode verify/infer` | verify 4.9 min + infer 16.6 min (ledger, after models exist) |
| `prod_v8/t3_unet/unet25_rot_loso_s{1..4}_sd0.pt` | no (0/4) | `exp_r8_t3_unet_spatial_synth.py` | 65.6 min / ≤3.4 GB |
| `prod_v9/t3_unet_sd1/unet25_rot_loso_s{1..4}_sd1.pt` | no (0/4) | `exp_r9_t3_unet_audit.py` (+ blind-fix script) | 104.8 min + 7.7 min |
| `prod_v10/{neuroclip_anscombe,neuroclip_pow75,neuroclip_crossmouse}/oof_T3_*_{mg49_t05,up_mg49_t05}.npy` | no (0/48) | `prod_train_v10.py --parts nc_ansc,nc_pow75,nc_cm` (can reuse `prod_v9/neuroclip_audit/nc_t3_strict_*` and Track 10.1B seeds) | ~205 min total for `prod_train_v10` (ledger); more if missing pre-reuse seeds are retrained from scratch |
| `prod_v10/neuroclip_anscombe/nc_ansc_full_*`, `neuroclip_pow75/nc_pow75_full_*`, `neuroclip_crossmouse/nc_cm_full_joint_sd*`, `whitener_full_*.npy` | no (0/31) | `prod_train_v10.py` | included in ~205 min ledger estimate |
| `prod_v10/neuroclip_{...}/nc_*_t3_*.pt`, `nc_cm_t3_joint_sd*.pt` | no (0/25) | `prod_train_v10.py` | included above |
| `prod_v10/t3_unet_v10/unet25_rot_v10_loso_s{1..4}_sd{0,1}.pt` | no (0/8) | produced by target script itself (`train_spatial_unet`, 20 ep × 8 models) | est. ~50–80 min GPU (compare ledger 65.6 min for 4 folds × 1 seed UNet with eval) |
| `prod_v9/neuroclip_audit/nc_t3_strict_{mice1,mice2}_sd{0..2}.pt` | no (0/6) | `exp_r9_neuroclip_audit.py` | optional fast-path copy in `prod_train_v10`; retrainable |

The target script's own OOF fusion sweep / N2N (not here) / blind inference of 15 full models × 2 mice plus
4-perm SwapGuard is not itemized in the ledger; est. ~60–120 min on one GPU. `exp_r10_t3_v10` is therefore
estimated at ~20–30 GPU-hours from an empty tree (sum of ledger items above plus est. target runtime). None of
the required model trees exist in our repo either: our lab has different architectures (`cnn.py`, KRR, etc.)
and none of `prod_v5..v10` or `cache/cluster_protos`.

### Round 11.0 target: `exp_r11_0_zero_retrain_high_leverage.py`

`--parts unit`: **ran and passed today** (no weights needed).
`--parts part_a` (Task-3 zero-retrain w_nc sweep + same-day N2N + same-day PostGW): needs the same Task-3
base as Round 10.4 (`cluster_protos`, `prod_v5`/`prod_v6`, FK1 MG49 cache, `KRR_v5`, `C_v5`/`D_white` OOFs),
plus `prod_v10` **T3 checkpoints** `nc_ansc_t3_*` (10), `nc_pow75_t3_*` (10), `nc_cm_t3_joint_sd*` (5) and
`prod_v6/{mouse}/A1_v6_eocf/t3_cal_seed_{0,1}.pt`. Missing (0/25 checkpoints). Part A is OOF-only, so it does
not need the FK2/UNet models or the cached `prod_v7/t3_day6_v7/t3_v7_mg49_ll_ens_*` test LLs. Same
~205 min `prod_train_v10` + upstream v5/v6/FK1 costs, plus est. ~20–40 min inference/eval.

`--parts part_b` (Task-2 column-purity weighted Woodbury LOO post-GW): requires the entire Task-2 LOSO chain:

| Required path | Exists? | Producer | Ledger cost |
|---|---|---|---|
| `prod_v9/t2_super_em/r9_t2_super_em_summary.json`, `super_em_cache/{fold}_{2dof,aff6}.npz` | no (0/10) | `exp_r9_t2_super_em.py --parts affine_diag,super_em` | 4.2 min + 106.7 min |
| `prod_v8/t2_v8_cv/{fold}.npz` | no (0/8) | `prod_train_v8.py` / `verify_v8_t2_all8_em.py` | 90.1 min `prod_train_v8` + verify |
| `prod_v10/t2_v10_cv/inEM_nc/{fold}_{2dof,aff6}.npz` | no (0/9) | `verify_v10_t2_all8_em.py --parts stage2_nc` (needs R9 summary + v5/v6/v7/v8/v10 T2 models/caches) | 361 min + 43.4 + 37.6 + 80.3 min suite (ledger) |
| `prod_v10/{3 families}/oof_T2_*_{tta9,mg49_t05,mg49_t10,up_*}.npy`, `*_embs.npz` | no (0/168) | `prod_train_v10.py` T2 LOSO | included in ~205 min |
| `prod_v10/{3 families}/nc_*_t2_*_{mouse}_s*_sd*.pt` | no (0/100) | `prod_train_v10.py` T2 LOSO | included in ~205 min |
| `prod_v10/t2_v10_cv/nc_aff6_cache/{ansc,pow75,cm}_mice1_s1_aff6.npz` | no (0/3) | `verify_v10_t2_all8_em.py` Stage 0 (auto-computed from T2 checkpoints) | small |

Part B adds roughly ~12–18 GPU-hours of Task-2 CV chain on top of the Task-3 upstream; total ~35–50 GPU-hours
sequential from scratch. `exp_r11_1_lean_core_lovo.py` and `exp_r11_2_neuroclip_transductive_pilot.py` share
the same missing prod_v5, prod_v6, prod_v9/v10 and FK caches (39–42 transitive local modules) and are likewise
blocked.

## Can the released 63.04 predictions supply any missing pieces?

No. `predictions_index.csv` has 30,200 rows resolved as: Task 1 = 2,720 `pixels`; Task 2 = 5,496 `index/bin`;
Task 3 = 10,028 `index/bin` + 11,956 `pixels`. `own_pixels.npz` holds 14,676 `uint8 [64,64]` images. There are
no logits, posteriors, neural embeddings, model files, or OOF predictions. Consequences:

- Cannot reconstruct OOF T3 bank LLs, Triple-NeuroCLIP embeddings, `B_nc_vis`, or train `UNet25Rot_v10` in the
  intended way; cannot recompute any open63 OOF metric.
- Can rebuild the exact 63.04 submission (already verified bit-exact) and use it as the **locked Task-1/Task-2
  base** for a single-task staggered Task-3 upgrade once Task-3 models are available.
- Can only serve as a read-only pseudo-reference for agreement/OCF diagnostics of any candidate on test; those
  diagnostics are not labels and cannot replace OOF evaluation.

## Realistic plan and concrete next commands

Recommended route: **Task-3-only Round 10.4 first** (highest value per prerequisite: reported OOF
25.643 → 26.419, Δ+0.776 ≈ +0.259 LB if transfer ~100%; reuses 63.04 Task 1/2). Then optionally Round 11.0
Part A (zero-retrain additions on the same Task-3 stack), and only then Part B if Task-2 is pursued.

Compute estimate:
- Task-3 Round 10.4: ~20–30 GPU-hours sequential on one RTX 4090D (~6–10 h wall if independent folds/views/seeds
  are sharded across the five idle GPUs: 0, 4, 5, 6, 7; GPUs 1–3 were busy with other users). Peak VRAM ≤4 GB;
  node03 has 50 TB free on `/work`.
- Round 11.0 Part A: +~0.5–1 h after Task-3 stack (mostly inference/N2N/PostGW).
- Round 11.0 Part B (Task 2): +~12–18 GPU-hours (Task-2 CV caches/EM chain).

Concrete staged commands (all under `open63_repro/`, GPU 4 example; each stage resumable/checkpointed):

```bash
cd /work/2026/guotianhang/siclink/open63_repro
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=4
PY=/home/2026/guotianhang/venvs/RL/bin/python
# already done: O_dir export + unit test; keep logs in logs/

# Stage 1 (~56 min): offline Spec435 prototypes (requires O_dir; best patch main to skip benchmark or run after v5)
$PY src/phase1a_cluster_protos.py --stages 64,128,256 --no-temp      # ~56 min

# Stage 2 (~7.5 h + ~4.6 h; can overlap independent views/mice on separate free GPUs where supported)
$PY src/prod_train_v5.py                                            # ~450 min
$PY src/prod_train_v6.py                                            # ~268 min
$PY src/prod_train_v6.py --parts recalib_t2                         # ~7 min

# Stage 3 (~23 min + ~100–195 min + ~65 min + ~105 min + ~21 min)
$PY src/exp_r7_fk1a_t3_mg49_and_rankr.py --parts mg49             # ~23 min
$PY src/exp_r7_fk2_spatial_ocf_synth.py --variants fcn19_b00        # ~100–195 min
$PY src/exp_r8_t3_unet_spatial_synth.py --n-seeds 1 --skip-unseen   # ~66 min
$PY src/exp_r9_t3_unet_audit.py                                     # ~105 min (+ blind-fix ~8 min)
$PY src/prod_task3_v7_mg49_fk2.py --mode verify                     # ~5 min
$PY src/prod_task3_v7_mg49_fk2.py --mode infer                      # ~17 min

# Stage 4 (~3.4 h): 5-seed triple NeuroCLIP T3 + full checkpoints
$PY src/prod_train_v10.py --parts nc_ansc,nc_pow75,nc_cm            # ~205 min (more without Track 10.1B seed reuse)

# Stage 5 (est. ~1.5–3 h): Task-3 v10 candidate + blind test preds (does not upload; writes under work/prod_v10/...)
$PY src/exp_r10_t3_v10_neuroclip_unet.py

# Stage 6 (est. ~0.5–1 h): Round 11.0 Task-3 zero-retrain additions (and Part B after Task-2 chain)
$PY src/exp_r11_0_zero_retrain_high_leverage.py --parts unit,part_a
```

Notes/risks:
- `prod_train_v10` reuses `prod_v9/neuroclip_audit/nc_t3_strict_*` and Track 10.1B `nc_pow75_*`/`nc_cm_*` if
  present; if absent it trains from scratch with its own seeds, so ~205 min (ledger) may be an underestimate.
- `phase1a_cluster_protos.py` currently runs a benchmark that loads prod_v5 OOFs; to create prototypes before
  Stage 2, patch `main()` (in the separate repro copy only) to skip `run_benchmark`, or move Stage 1 after Stage 2.
- `exp_r10_t3_v10` trains its 8 UNet25Rot_v10 checkpoints inside itself; it is restartable via existing `.pt`
  files. It saves preds to its `DAY8_OUT_DIR`, never packages/uploads.
- Any eventual submission must be a new staggered single-task archive with Task 1/2 locked 100% to the 63.04
  base; no upload is authorized here.

## Artifacts / verification

- Committed in repo: `reports/DAY19.md`, `reports/day19_dependency_audit.json`,
  `reports/day19_logs/{r11_0_unit.log,r11_0_unit_summary.json,r10_t3_attempt.log,odir_validation.log,ocf_exact_dir_export.json}`,
  `scripts/audit_open63_day19.py`.
- Separate reproduction tree (not committed): `/work/2026/guotianhang/siclink/open63_repro/` with remapped
  `src/`, `work/cache/ocf_exact_dir_2748.npy`, `logs/`, `reports/`, `README.md`.
- No uploads; no changes to existing outputs/caches/assets; git status shows only the new Day-19 files.
