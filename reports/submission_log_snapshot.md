# SiClink submission log

## Submission 1 (actual v1)

- Submitted: 2026-12-20 06:35:36 UTC (14:35 Beijing)
- Kaggle ref: 60152206
- Team: Huuuky (huuuky)
- File: `siclink_lab/outputs/actual_v1/kaggle_submission.zip` (7,590,751 bytes)
- SHA-256: `06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0`
- Description: v1: KRR + calibrated 3-seed CNN TTA fusion; T1 Hungarian, T2 adapted pure MBR, T3 pure MBR
- Status: COMPLETE
- **Public LB score: 50.57975**
- Rank at reading: 209 / 505 teams
- Leaderboard context at reading: top1 68.76929; rank10 cutoff 64.19242
- Proxy estimate before upload: 51.8636 (mixed per-task decoder). Difference -1.28.

Pipeline: reused existing proxy-trained models (T1: 2408-picture model; T2: sessions1-3 model + session5 readout-slot self-training; T3: 3-repeat model), Day-6 full-eigenbasis calibrated Gaussian likelihood, KRR+CNN score fusion α=2.5, per-task decoders (T1 Hungarian; T2 adapted pure MBR; T3 pure MBR), exact Day-10 T1 candidate glyphs.

Daily submission quota for 2026-12-20 used.

## Submission 2 (v2, prepared, not yet uploaded)

- Created: 2026-12-20 16:17 Beijing (after the Day-12 full-data retraining)
- File: `siclink_lab/outputs/actual_v2/kaggle_submission.zip` (7,585,612 bytes)
- SHA-256: `7b51217154fd4bd1879fcacfc9b584c64e36a17b46ddee757224c591cca66c27`
- Models: 5 seeds per mouse/task, 90 epochs; T1 full 2748, T2 all 4 sessions, T3 all 4 repeats; final KRR refit full-data.
- Actual session5 label-free T2 shift: mice1 (-1,0), mice2 (0,-1).
- Validation passed; 132 tests pass; commit eace041.
- Planned upload: after 00:00 UTC (08:00 Beijing), 2026-12-21.

## Submission 3 (v3, prepared, not yet uploaded)

- Created: 2026-12-20 19:13 Beijing (Day-13, 10-seed expansion)
- File: `siclink_lab/outputs/actual_v3/kaggle_submission.zip` (7,588,758 bytes)
- SHA-256: `f548837e72ba95cbb33c00f7181201b51b69d8cc6a55248258f3d232bb777ca1`
- Models: 10 seeds per mouse/task, 90 epochs; same full-data setup as v2, same T2 shift; 5,297 rows changed vs v2 (17.54%: T1 3.38%, T2 15.99%, T3 19.68%).
- Validation passed; 141 tests pass; commit 87b7562.
- Recommendation: upload v3 first at the next quota; keep v2 as fallback.

### v3 result (uploaded)

- Submitted: 2026-12-21 02:55:46 UTC (10:55 Beijing), Kaggle ref **60196351**
- Status: COMPLETE; **public LB 52.70033** (v1 = 50.57975 → **+2.12058**)
- Rank 202 / 535 at reading; top1 68.76929; rank10 cutoff 65.12479
- Daily quota for 2026-12-21 (UTC) used.
- v2 (5-seed full-data) remains unuploaded; v3 (10-seed full-data) is the current best.

## Probe A (prepared for 2026-12-22 quota)

- File: `outputs/probes/probe_v3_black_t3_submission.zip` (2,061,416 bytes; local copy `siclink_probe_v3_black_t3_submission.zip`)
- SHA-256: `d9a52a584dc9da874a3087f74069163de3334e4a8cd7c9761abdf3a80bf1076b`
- Prediction = v3 except all 21,984 task3 rows replaced with a blank 64×64 black image. 30,200 rows, verified.
- On upload: score P = (S1+S2)/3 -> S3 = 3×(52.70033−P).

### Probe A result (uploaded)

- Submitted: 2026-12-22 02:29:33 UTC (10:29 Beijing), Kaggle ref **60250003**
- Status: COMPLETE; public LB **45.78372**
- **Derived: S3 = 3 × (52.70033 − 45.78372) = 20.74983**
- S1 + S2 = 137.35116. If T1 ≈ 99.49 (proxy), then **T2 ≈ 37.86** (proxy was 35.46). T1 not yet measured by probe; needs a T2-blank probe for exact S1/S2.
- Actual T3 is close to proxy (20.64 → 20.75); T2 appears to be the main gain from v3.
- Best score remains v3 **52.70033**. Daily quota for 2026-12-22 used.

## v4 (exact OCF utility) — prepared 2026-12-22

- Exact 2748×2748 official-OCF utility matrix computed (7,552,704 ordered pairs, 6 GPU shards, ~19.7 min); SHA `de33bb50…321f`.
- Proxy MBR re-evaluation: T3 20.6419→20.6511; T2 35.4612→35.4733 (tiny gain).
- Actual v4 archive: `outputs/actual_v4_exactutil/kaggle_submission.zip`, 7,580,499 bytes, SHA `dd0dbeb444790f2c567db6b3baecb7b6ad7b85788b469404b72001497d3b86b4`, commit `b8a3a25`; v3→v4 changed 1,173 rows (3.884%).
- Prepared T2-blank probe: `outputs/probes/probe_v3_black_t2_submission.zip`, SHA `a6d2900f1ed5cf9b331fe917f5ec935cd56fd6d2b066501c3e155a4651beee08` (30,200 rows validated). Upload -> P2=(S1+S3)/3. With known S3=20.74983: S1=3×P2−S3; and S2=3×(52.70033−P2).
- Next quota (2026-12-23 08:00 Beijing): choose T2-blank probe (recommended for diagnosis) or v4 (tiny expected gain).

## Day-15 experiment (no submission) — proxy +0.74

- Discovered: stop final row-zscore; use `S = 2*zrow(KRR_raw) + 0.5*ll_CNN_raw`, Sinkhorn directly on S (T=1, 500 iters), pure MBR + exact U.
- Proxy: T2 35.4733→36.0858, T3 20.6511→22.2599, T1 Hungarian 99.4878 unchanged → **52.6112** (was 51.8707), +0.7405; all 10 T2/T3 blocks improve.
- Commit c82ca80, 167 tests. Not yet converted to actual v5 archive.

## Day-16/17 T1 diagnostic (2026-12-22)

- Compared v3/v4 with public 59.31 v40 predictions (diagnostic only). T1 agreement only 2509/2720 = 92.24% vs their ~98.8%; implies our T1 likely 91–93%, not 99.5%. Then T1+T2=137.35116, T3=20.74983 → T2 ≈44–46.
- Day-17: T1 decode without final zrow 2528/2720 (94.8419 pseudo-OCF); self-trained T1 readout slot 2543/2720 (95.2602); cross-session EB λ=0.25 2600/2720 (97.0053) but a 4-trial true-label proxy warns strong EB may overfit; depth-0 pilot worse.
- No upload; no new archive built. Commit 0a5bd0f after cd78419.

## v5 (prepared 2026-12-22)

- File: `outputs/actual_v5/kaggle_submission.zip` (5,272,968 bytes), SHA-256 `8ac5a177a1c6f1658cf59c29931340ae13f06a51c5b00a17df97cefd35a51c44`; commit b396545; 205 tests pass.
- T2/T3: Day-15 scoring `S = 2.0*zrow(KRR_raw) + 0.5*ll_CNN_raw`, Sinkhorn T=1 500 iters, pure MBR exact U. T1: Day-17 self-trained per-session slot, raw-fused Hungarian (no final zrow), KRR α=2.5. No EB.
- v5 vs v3 changed 20,669 rows (68.44%): T1 81, T2 3,349, T3 17,239.
- Not uploaded. Proxy: T2 36.0858/T3 22.2599 (true-label), T1 pseudo 95.2602 vs baseline 94.3899.

### v5 result (uploaded)

- Submitted 2026-12-23 02:23:10 UTC, ref 60307381; COMPLETE
- **Public LB 53.00738** (v3 52.70033 → +0.30705); rank 236 / 588; top1 92.25271, top10 69.52552
- Daily quota 2026-12-23 used. Best = v5 53.00738.

## Open63 public solution rebuild (2026-12-23)

- New public reproducible solution: shipeixing / siclink-v10-open-solution-lb-63-03739 (LB 63.03739, ref 60246391); code dataset downloaded to assets/63_open_solution.
- Rebuilt with their rebuild_submission.py: pixel SHA MATCH b41c259a…4ed61; zip `converted` at outputs/actual_open63/kaggle_submission.zip (26,530,767 bytes; sha256 bf6fb196…ae2e6). Local: siclink_actual_open63_submission.zip.
- Not uploaded. Suggest using next quota (2026-12-24 08:00 Beijing) on this 63.03739 candidate.

### open63 result (uploaded)

- Submitted 2026-12-24 02:23:49 UTC, ref 60368004; COMPLETE
- **Public LB 63.03739** (v5 53.00738 → +10.03001), rank 66 / 608
- Top1 98.45671, top10 cutoff 94.83312 (leaderboard has multiple 90+ scores, anomalies still growing)
- Daily quota 2026-12-24 used. Best = open63 63.03739.

## Day-20 Task-3 Round 10.4 candidate (created 2026-12-24 17:56)

- Rebuilt open63 Task-3 stack from scratch (~5.35 h, 30 GB checkpoints): v5/v6 → FK1/FK2 → UNet v10 → neuroclip → v10 → target.
- New T3 OOF 26.1591 (published claim 26.419; +0.516 vs script reference 25.643; prototype reproduction offset -0.260). R11 Part A no net gain.
- Staggered archive: `open63_repro/work/day20_staggered/siclink_day20_t3_r104_v10_kaggle_submission.zip` (20,002,790 B, sha256 ba4cbf1474a9927e4e8077b275750fe015b9f087dfe90b4cf389fbae915ee570); T1/T2 locked to 63.04; T3 changed in 14,850/21,984 rows.
- Not uploaded. Expected LB ≈63.037 + ~0.17 (if transfer), maybe 63.21.

### Day-20 T3 candidate result (uploaded)

- Submitted 2026-12-25 05:44:59 UTC, ref 60429308; COMPLETE
- **Public LB 63.23343** (previous 63.03739 → +0.19604), rank 85 / 642
- Top1 98.60520, top10 cutoff 97.76021
- Daily quota 2026-12-25 used. Best = 63.23343.

## Day-21 T3 margin=0 candidate (created 2026-12-25 16:22)

- File: `open63_repro/work/day21_staggered/siclink_day21_t3_r104_v10_m0_kaggle_submission.zip` (26,964,572 B; sha256 3e05ff1f6f130dcc8e17faffec3eefb5e0b185715cbac5e86ff5e71c536e99e1).
- OOF 26.3381 (vs current 26.1591; +0.179), dSG +12.8897 (slightly lower than 12.9039). T1/T2 identical to 63.23343; T3 changed 19,423/21,984 rows vs base (9,960 vs m1 candidate).
- Not uploaded. Next quota 2026-12-26 08:00 Beijing.
- Day21 Task-2 chain incomplete (opencode stopped with 'Insufficient Balance' at 02:23): v5 T2 views, v6 T2 recalib, some v10 T2 NC states partially built; prod_v9/superEM absent; no Task2 candidate.

### Day-22 Task4 DDPM baseline result (uploaded)

- 2026-12-26: discovered competition update (Task 4, 30,800 rows, max 150): S_final=(S1+S2+S3)/3+0.5*S4.
- First attempt of Day21 T3-m0 was ERROR: 30,200 rows but 30,800 expected.
- Trained official Task4 conditional DDPM starter on session6 (10 epochs, 2 mice), merged 600 preds with 63.23343 T1-3 base, valid 30,800 rows; uploaded ref 60479506.
- **Public LB 67.88622** = 63.23343 + 0.5*9.30558; T4 baseline OCF ~9.31. Rank 119/663; top1 121.20256, top10 114.14711.
- Zip SHA 0e55d9c2d5ce3fb52835bd4ce2414f9f6b0509a301fd26662ff1f3a6400a080b, ref 60479506.

## Public LB110.87 solution (prepared 2026-12-26)

- Found moranzavdi: "SiClink | All Four Tasks | LB 110.87" (notebook + dataset "SiClink Four Tasks Data", Dec25).
- Uses presentation order recovered from spikes (hosts allowed) for T1–T3 (old 91.54) + Task4 generative response models (~+17).
- Reconstructed 30,800-row submission from reference.npz + answers_task4.npz with their gallery/glyph; pixel sha 4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6; format check passed via official adapter.
- Not uploaded (today quota already used for 67.88622). Next quota 2026-12-27 08:00 Beijing.

### LB110.87 candidate result (uploaded)

- Submitted 2026-12-27 03:49:58 UTC (Beijing 11:49), ref **60534280**; COMPLETE.
- **Public LB 110.87374** (previous 67.88622), rank **59 / 693**.
- Top1 122.15550; top10 cutoff 118.94728.
- 30,800-row submission rebuilt from moranzavdi Four Tasks Data (reference.npz + answers_task4.npz), pixel sha 4e0f8f15…75fb6; zip sha 51eea278…c6d60.
- Daily quota 2026-12-27 used. Best = 110.87374.
