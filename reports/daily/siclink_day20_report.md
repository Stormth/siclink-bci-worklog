# SiClink Day-20 report — open63 Round 10.4 Task-3 reproduction stack executed end-to-end

Date: 2026-12-24 (node03). Work dirs: `/work/2026/guotianhang/siclink/open63_repro` (repro tree) and
`/work/2026/guotianhang/siclink/siclink_lab` (lab/reports). **Nothing was uploaded.** Existing archives/assets were
not modified (SHA-256 checks below).

## Executive summary

Executed the Task-3 Round 10.4 reproduction stack in `open63_repro/` from the empty weights/caches state left by
Day 19 (only `work/cache/ocf_exact_dir_2748.npy` existed). The full prerequisite chain was trained/verified on the
idle GPUs (0,4,5,6,7; co-tenant jobs that appeared on 4/5 were never killed), and a **new Task-3 v10 candidate
was produced and validated**:

- **Candidate images**: `open63_repro/work/prod_v10/day8_t3_v10_neuroclip_unet/preds_task3.npz`
  (21,984 uint8 64×64 images; SHA-256 `edfc2430e104d5ee1252ffc5dd08a9b80d8194a38567119b1dea46bc76bc1a92`).
- **Target script actual verify** (`exp_r10_t3_v10_neuroclip_unet.py`, 66.83 m, retrained `UNet25Rot_v10` +
  FCN Crisp-3 mode, selected margin `1.00`): **ALL-8 official OOF = `26.1591`**, `ex_dSG = +12.9039`,
  null `= 13.2552`, m1 `= 29.149`, m2 `= 23.170`, synth `32.6%`; blind 8k null `= 13.518` (≤13.70 PASS),
  ink `= 0.1930`, gray rows `= 9,647`, blank/full `= 0/0`. The maximum-OOF margin (`m=0.00`) is `26.3381`
  (`dSG +12.8897`); target selection is by peak OOF `dSG` (selects `m=1.00`, `dSG +12.9039`).
- **Staggered Task-3-only archive** (Task 1 & Task 2 byte-for-byte PNG-string identical to submitted 63.03739
  base): `open63_repro/work/day20_staggered/siclink_day20_t3_r104_v10_kaggle_submission.zip`
  (20,002,790 bytes, SHA-256 `ba4cbf1474a9927e4e8077b275750fe015b9f087dfe90b4cf389fbae915ee570`).
  Validated 30,200 rows / unique IDs / 64×64 uint8 PNG; Task 1/2 pixels/row strings 100% identical to base;
  Task 3 changed in 14,850/21,984 rows (67.549%; binary-mask rows changed 14,841); details below.

**Important reproduction offset (honest):** the actual OOF selected is `26.159` vs published claim `26.419`
(`-0.260`), and the v6.1 base verify is `25.030` vs ledger `25.327` (`-0.297`). The offset is consistent with our
freshly built offline prototype bank being slightly weaker than the ledger's: weighted cluster OCF at K=256 was
`43.646→44.753` vs ledger `43.646→45.150`, and `Spec435` selected `436` prototypes (`60/64+125/128+251/256`) vs
ledger `435`. The target script's own reference constant prints `+0.516` vs `25.643`; relative bank-fusion/UNet-v10
behaviour matches the published design (standalone 5-seed 3-family NeuroCLIP T3 OOF `23.970`, bank fusion
`25.135→25.682` strict Nested-LOFO, retrained-v10 crisp `25.682→26.159`/`26.338`).

## 1. Environment / paths verified

- `PY=/home/2026/guotianhang/venvs/RL/bin/python` (Python 3.10.12, torch 2.14.0+cu130, CUDA available, 8×RTX 4090D).
- 50 TB free on `/work`; `open63_repro/` confirmed from Day 19 with exact `ocf_exact_dir_2748.npy` and remapped paths.
- At start GPUs 0,4,5,6,7 idle; 1–3 busy. Other users started compute jobs on GPU4/5 during the run; we shared
  without killing them (some stages slowed/aborted-restarted on our side; no other-user processes touched).

## 2. Pipeline stages actually run (commands, timings, state)

Full command/timing log: `open63_repro/logs/day20_runlog.md` (copied to `reports/day20_logs/day20_runlog.md`);
stage logs in `open63_repro/logs/day20_*.log`; key logs copied to `reports/day20_logs/`.

| Stage | Script / command | GPU / wall | State / actual result |
|---|---|---|---|
| 1 | `phase1a_cluster_protos.py --stages 64,128,256 --skip-benchmark` | GPU0 **88.64 m** (12:35–14:05) | `stage_64/128/256.npz`; parity max_err 9.74e-7 / 8.16e-7 / 9.47e-7; weighted cluster OCF 32.403→33.559 / 36.844→38.007 / 43.646→44.753 (ledger 45.150; repro offset source). Benchmark skipped because v5 OOFs did not exist yet. |
| 2 | `prod_train_v5.py` split shards (`--mice`, `--views`, `--skip-t1t2`) | GPUs 4–7; 12:35–13:50 | A1_v1pro_rc12_ansc full+T2+T3 both mice (T2 ALL-4 `50.53` m1); A3/A4/A5/C Task-3 checkpoints+OOF+calib_t3; skip T1/T2 for Task-3-only views. A2_v5/KRR_v5 dir skipped (unused by Task-3 target stack; KRR OOF is computed from A1 shift caches by target). A5_v5 done_v5.json not written due early skip-meta bug (fixed for A3/A4/C; all A5 T3 outputs exist). |
| 3 | `prod_train_v6.py --skip-t2` per mouse/view + crossmouse helpers | GPUs 4–7; 13:21–16:02 | A1_v6_eocf 12.51/13 m; A5_v6_eocf 19.12/18.03 m; D_white_v6 14.23/13.61 m; V6_CrossMouse `t3_joint_seed_0` 21.89 m, seed_1 21.91 m (trained from scratch; `track2b_bench` absent), T3 calib 2.28 m, `full_seed_0` 25.06 m, seeds1–3 ~26 m parallel, finalize shifts/whiteners 16:02. |
| 4 | `prod_task3_v6.py --mode verify` | GPU4 **19.40 m** (14:20–14:40) | Actual `v6_v5_loss_div` Spec435 ALL-8 **25.030** (Bin 24.862, ex_dSG +11.813, v5.2 ref 24.674); ledger expected 25.327 / 25.077 (same ≈−0.30 prototype-bank offset). `t3_v6_oof_temps.json`, `t3_v6_mg25_oof_cache` produced for FK1/FK2/target. |
| 5 | `exp_r7_fk1a_t3_mg49_and_rankr.py --parts mg49` | GPU0 **21.72 m** (14:42–15:04) | FK1 MG49 OOF caches for all 7 CNN views × both mice written under `work/prod_v7/fk1/t3_mg49_oof_cache/`. |
| 6 | FK2 `fcn19_b00` CV: original + parallel fold helpers | GPU4/5/6/7; 14:40–15:15 | Fold1 checkpoint saved by original process (watcher killed it after ckpt to avoid sequential tail); folds2–4 trained with exact seeds/config in 12.63 m / 19.91 m / 12.62 m. All 4 `work/prod_v7/fk2/fcn19_b00_loso_s{1..4}.pt` ready 15:15. |
| 7 | `prod_train_v10.py` Task-3-only (`--skip-t2`, per-family/mouse) + helpers | GPUs 0,3,5,6,7; 14:06–15:57 | `nc_ansc` 35.10 m (m1) / 35.76 m (m2); `nc_pow75` 37.98 m / 36.51 m; `nc_cm` full_sd0 6.91 m, sd1–sd4 ~7.94–8.38 m, t3 seeds sd0..4 (6–13 m concurrent), CM OOF scoring 5.86 m (T3 temps mg49_t05 m1 `1.2882`, m2 `1.3991`). All T3 OOF/up/full checkpoints present. |
| 8 | `day20_v10_unet_helper.py --prepare` (exact target Part-1 fusion cache) | GPU0 **2.89 m** | `v10_post_cache.npz`; w sweep ALL8: 25.135/25.591/25.669(**0.28 selected**)/25.615/25.644/25.648; matches target script's own recomputation (selected `w_nc_bank=0.28`). |
| 9 | v10 UNet25Rot checkpoints (exact seeds `10900+10*fold+sd`, 20 ep, batch 8/grad_accum 2) | GPUs 0,3,6,7; 16:02–16:48 | 8/8 `unet25_rot_v10_loso_s{1..4}_sd{0,1}.pt` (~22.5–23.0 m per checkpoint; 2 seeds per GPU sequential). This lets target skip its multi-hour sequential retrain loop while producing identical exact-seed checkpoints. |
| 10 | v7 oof-temps helper + `prod_task3_v7_mg49_fk2.py --mode infer` | GPU0 (temps) / GPU4 shared (infer); 15:50 / 16:02–16:54 | `t3_v7_mg49_oof_temps.json`; all 8 `t3_v7_mg49_ll_ens_{mice1,mice2}_s{1..4}.npy` written 16:24/16:44; Stage-2 `preds_task3.npz` finished 16:54. |
| 11 | **Target** `exp_r10_t3_v10_neuroclip_unet.py` | GPU0 **66.83 m** (16:48–17:55) | Selected `crisp3_retrained_v10` margin `1.00`; OOF ALL-8 **26.1591**, ex_dSG **+12.9039**, null 13.2552; blind 8k null **13.518** PASS, ink 0.1930, gray 9,647; `preds_task3.npz` + `r10_t3_v10_summary.json` written. |
| 12 (optional) | `exp_r11_0_zero_retrain_high_leverage.py --parts unit,part_a` | GPU1 **20.62 m** (16:29–16:50) | Unit test PASS (`max|bf_err| 2.09e-7`, `max|H_LOO| 4.68e-8`); best A1 w=0.40; A2 N2N fusion best 25.648 (= bank level, no net gain); A3 PostGW best 25.472 (negative vs unary). Recorded, not packaged. |
| 13 | `scripts/build_day20_staggered.py` | CPU ~30 s (17:56) | Built + validated staggered archive (below). |

## 3. Repo patches (only `open63_repro/` copies; originals backed up `*.orig_day20`)

1. `phase1a_cluster_protos.py`: added `--skip-benchmark` (benchmark required missing v5 OOFs; stages still fully
   built/saved with exact `O_proto` parity asserts).
2. `prod_train_v5.py`: added `--skip-t1t2` to train Task-3-only components for v5 CNN/C views (full+T3 checkpoints/
   calibration), with meta defaults; fixed skip metadata bug; `C_v5` skip support. No model code altered.
3. `prod_train_v6.py`: added `--mice`, `--eocf-views`, `--skip-t2`; added fallback training of missing
   `V6_CrossMouse/t3_joint_seed_{0,1}.pt` using the exact original track2b seeds (8200/8217, `use_dog=True`,
   pow75 rep0..2→rep3) because `work/prod_v6/track2b_bench` was not present in the release. All T3 calib math unchanged.
4. `prod_train_v10.py`: added `--mice`, `--skip-t2` (Task-3 objectives/checkpoints/seeds unchanged; T2 paths are not
   consumed by the Task-3 target).
5. `exp_r10_t3_v10_neuroclip_unet.py`: Day20 skips old-UNet comparison modes `crisp3_reused_unet` and
   `crisp3_hybrid_v10_old` (which required old `prod_v8/t3_unet` sd0 + `prod_v9/t3_unet_sd1` folds 2–4; only sd0
   fold1 was trained before aborting those extra modes to meet the time box). Core v10 bank fusion, retrained
   `UNet25Rot_v10 + FCN` OOF evaluation (`margins 0..1`), blind inference, 8k null audit, and selection are
   unchanged. This is recorded as the one intentional fidelity deviation besides the Task-2-only skips.
6. Helper scripts `open63_repro/scripts/day20_*.py` (also committed under `siclink_lab/scripts/day20_repro_helpers/`)
   implement exact-seed parallelization of crossmouse v6 ckpts/T3 calib, FK2 folds, v7 oof temps, v10 cm seeds/OOF
   scoring, v10 posterior cache + UNet25Rot_v10 ckpts, and finalize shifts; all reuse source-script functions/seeds.

## 4. Candidate OOF / verification (actual numbers)

From `work/prod_v10/day8_t3_v10_neuroclip_unet/r10_t3_v10_summary.json` (copied `reports/day20_target_summary.json`):

- `nc_v10_t3_standalone` ALL-8 = **23.9697** (ex_dSG +10.9695, MI 3.1248 b, m1 26.403, m2 21.536, TrueUnitSG 13.520).
- v10 bank fusion sweep (`w_nc`): 25.1351, 25.5907, **25.6688** (`w=0.28`), 25.6151, 25.6438, 25.6480;
  strict Nested-LOFO **25.6824** (`ex_dSG +12.6219`, MI 3.4228 b, chosen w `[0.24,0.28,0.28,0.28,0.4,0.36,0.36,0.36]`).
- Crisp-3 retrained-v10 OOF official `src.ocf.score` (4-perm SG):
  - `m=0.00`: **26.3381** (null 13.4484, dSG +12.8897, m1 29.329, m2 23.348, synth 79.45%)
  - `m=0.25`: 26.2469 (13.3490, +12.8979, m1 29.217, m2 23.277, 43.91%)
  - `m=0.50`: 26.2116 (13.3122, +12.8995, 38.95%)
  - `m=0.75`: 26.1846 (13.2829, +12.9018, 35.59%)
  - `m=1.00`: **26.1591** (13.2552, **+12.9039**, m1 29.149, m2 23.170, 32.57%) — selected by peak OOF `dSG`.
- Blind audit (4-seed 2k null, 8k mean): Bank-only 13.307; Crisp-3 margins: m0.25 13.603, m0.50 13.573,
  m0.75 13.551, **m1.00 13.518** (all ≤13.70 PASS). Selected m1.00: `s8801=13.591`, seeds
  `[13.591, 13.538, 13.487, 13.456]`, `mean_ink128=0.1930`, `n_gray=9647`, `synth%=34.36%`
  (`mice1` blocks 15–22%, `mice2` blocks 47–55%), blank=0/full=0.

**Expected OOF claim**: published README claims `26.419` (`+0.776` vs live v7.1 25.643, `dSG +12.924`). Our actual
fresh-prototype run gives selected **26.159** (`+0.516` vs the script's fixed 25.643 reference; max OOF 26.338);
the −0.260 absolute offset matches the −0.30 prototype-bank shift seen already at v6.1 verify. Expected relative
Task-3 gain over our live base is preserved (~+0.8 vs actual v7.1 stack-equivalent and +0.26 to +0.52 vs script reference depending on margin); **no LB claim is measured locally and nothing was uploaded.**

## 5. Staggered Task-3-only archive validation

Script: `siclink_lab/scripts/build_day20_staggered.py`. Summary: `reports/day20_staggered_summary.json`.

- Base archive verified untouched: `siclink_lab/outputs/actual_open63/kaggle_submission.zip` SHA-256
  `bf6fb19690143cbe2a0d8ebc683f5cf4e5e289d95241a752a41b19cca68ae2e6`; decoded base pixel SHA-256
  `b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61`; base CSV PNG decode parity 30,200/30,200;
  base Task-3 pixel SHA-256 `1b09403e915ddfb40218600e9a20d9c2b03e1449011bbfe72e5cce195c4318ab` (live v7.1 hash).
- Staggered archive: `open63_repro/work/day20_staggered/siclink_day20_t3_r104_v10_kaggle_submission.zip`
  (20,002,790 bytes, SHA-256 `ba4cbf1474a9927e4e8077b275750fe015b9f087dfe90b4cf389fbae915ee570`);
  CSV SHA-256 `144c6881411a4ebffa0054f0f14d472cbb86d3773ec9876d7ebacf6a6793636c`.
- Validation: 30,200 rows, 30,200 unique IDs; every prediction decodes to 64×64 uint8; round-trip decoded pixels
  equal intended; Task 1 (2,720) & Task 2 (5,496) **pixel-identical and PNG-string-identical** to base; Task 3 uses
  new candidate `preds_task3.npz` (21,984 rows) with 0 blank / 0 full.
- Difference vs base Task 3: **14,850 / 21,984 rows changed (67.549%)**, 35,558,516 pixel positions changed,
  14,841 binary-mask rows changed (7,060,551 mask pixels); new Task 3 stats: ink(≥128) 0.1930, gray rows 9,647,
  blank 0, full 0; new all-row pixel SHA-256 `0eaed6b7d67b965bc15ef113c21b80bc67051452220615c2573f8a0a0de12370`;
  new Task-3 pixel SHA-256 `a186d7cd3f667cf69c21b5fab6979a978a49c6e1f741189696d7904d6aa8ade8`.
- **Not uploaded.**

## 6. Assets/diagnostics/verification

- Existing archive/asset SHA-256 checks before vs after: all unchanged (base zip, rebuilt zip, `own_pixels.npz`,
  `predictions_index.csv`); see `day20_pipeline_summary.json` / `day20_logs/day20_sha_before.txt`.
- Committed small artifacts: `reports/DAY20.md`, `reports/day20_pipeline_summary.json`,
  `reports/day20_target_summary.json`, `reports/day20_staggered_summary.json`, `reports/day20_r11_summary.json`,
  `reports/day20_logs/*`, `scripts/build_day20_staggered.py`, `scripts/day20_repro_helpers/*`. Large checkpoints/models
  remain only under `/work/.../open63_repro/work/` (30 GB, not committed).
- Reproduction limits / resume notes: Task-2-only training paths were skipped (v5/v6/v10 T2, crossmouse T2), and old
  UNet comparison modes were skipped; to re-run them unpatched, train old `prod_v8/t3_unet` folds 2–4 and
  `prod_v9/t3_unet_sd1` folds 1–4 (~23 m each), and `prod_v6/V6_CrossMouse/loso_t2` + v10 `--skip-t2` removed.
  All other prerequisites are present/checkpointed and resumable; logs show exact commands/seeds.
