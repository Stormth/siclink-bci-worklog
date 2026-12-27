# Analysis scripts (post-2026-12-25)

These are the small research scripts we used while reconstructing the public 110.87 solution and running the Task-4 response-model retraining. They are **not** a polished package: most contain cluster paths under `/work/2026/guotianhang/siclink/...` that need editing.

## Rebuild / check

- `build_moranzavdi_110.py` — build the 30,800-row 110.87 submission from `reference.npz` + `answers_task4.npz`; outputs zip and pixel SHA.
- `t3_decision_analysis.py` — compare public `reference` vs expected-OCF MBR on `order_answers_task3`; count changes.
- `t3_perm_check.py` — count unique character choices per recording (checks the T3 reference is not necessarily a permutation after MBR).
- `t2t3_permutation_analysis.py` — Hungarian / expected-accuracy check on T2 and T3 probability tables.
- `t2_mbr_check.py` — compare T2 reference with argmax/MBR.
- `t4_linear_inversion.py` — PCA + ridge linear response→image inversion baseline (failed: 14.6/12.7 OCF).
- `build_font_images.py` — render all 8,105 `table_chars.txt` via SourceHan (8099 succeeded; skip raster-overflow chars).
- `make_base_pool.py` — combine 2748 training pictures + 5353 font extras into `pool.npz`.
- `avg_pred.py` — average the 4 clean-model prediction files `e_mice*_6pc*.npz` into `e_mice*_6avg.npz`.
- `t4_check_baseline.py` — held-out 343 check OCF for likelihood-selected best practice image, using `dec.data(...,'avg',300)`.
- `font_leak_analysis.py` — check nearest-pixel distances between font extras and training/check/T1 images (min Hamming=77; no leakage).

## Not in `code/analysis`

The large third-party Task-4 source (`moranzavdi` `exp260_task4` etc.) is not copied here; it is available from the public dataset linked in `docs/references.md` (Apache-2.0). We used it in a working copy at `/work/.../moranzavdi_repro`, with small path/Pillow compatibility fixes described in `docs/retraining-2026-12-27.md`.

## Note

Our scripts are research code, no warranty; they use absolute paths and assume the public datasets are already unpacked. Runs used the RL venv on node03 (`/home/2026/guotianhang/venvs/RL/bin/python`). No tokens are included.
