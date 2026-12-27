# SiClink Day-21 report — Task-3 margin=0 candidate + open63 Task-2 stack (in progress)

Date: 2026-12-25 (node03). Work dirs: `open63_repro/` and `siclink_lab/`. No uploads.

## Task A — Task-3 Round10.4 margin=0.00 candidate (COMPLETE, not uploaded)

Built from exact Day-20 cached blind v10 LLs + 8 UNet25Rot_v10 + 4 FCN checkpoints (no retraining) with
target script synthesis/gating logic; m1.00 rebuild is byte-exact vs Day-20 candidate (0 changed rows).

- Candidate images: `open63_repro/work/prod_v10/day21_t3_v10_m0/preds_task3.npz` (21,984 uint8 64x64),
  SHA-256 `e0a5eff76cac7272ffa7d4d740f3e9d8bd86cbc75dc625e2c9c4687bb401978c`.
- Official OOF (m=0.00, from Day-20 target sweep): ALL-8 **26.3381**, null 13.4484, ex_dSG **+12.8897**,
  d_vs_v71 +0.6951 (vs m1.00 selected 26.1591 / dSG +12.9039; m0 has higher OOF OCF by +0.1790,
  lower dSG by -0.0142; not uploaded).
- Blind candidate stats: synth%=79.67% mean (blocks m1 71.1–75.7%, m2 86.2–86.5%), ink128=0.1928,
  gray rows=18,073, blank=0, full=0, 21,984 unique rows; changed rows vs Day-20 m1 candidate = 9,960 (45.306%).
- Staggered archive: `open63_repro/work/day21_staggered/siclink_day21_t3_r104_v10_m0_kaggle_submission.zip`
  (26,964,572 bytes; file SHA-256 `3e05ff1f6f130dcc8e17faffec3eefb5e0b185715cbac5e86ff5e71c536e99e1`;
  CSV SHA-256 `72be5371c1418e4c198b8f615f93f985ac3e74faca74e84236372d06c5736d80`).
  Validation: 30,200 rows / unique IDs / all PNG decode 64x64 uint8; round-trip pixel equality; Task1 (2,720)
  and Task2 (5,496) pixel- and PNG-string-identical to open63 base AND to the current submitted 63.23343
  Day-20 archive; Task3 uses m0 candidate; 0 blank/full. Task3 changed vs base: 19,423/21,984 rows (88.351%,
  41,981,382 pixels; binary mask 16,045 rows / 6,986,724 px); vs Day-20 m1 candidate 9,960 rows.
  Base open63 zip SHA `bf6fb196...` and Day-20 archive SHA `ba4cbf14...` verified untouched. No upload.

## Task B — open63 Task-2 development stack (running; details in final report)
