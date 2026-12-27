# SiClink Day-10 report — exact Task-1 candidate set (340) and glyph renderer

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified and nothing was uploaded. No model
was trained and no submission was produced.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Exact glyph renderer + asset loader | `siclink_lab/glyph_render.py` | Source Han Sans SC 2.005 (`assets/fonts/SourceHanSansSC-Regular.otf`) at font size 1600, 2000×2000 canvas with **unclipped ink bbox** centred by integer `// 2` floor offsets, LANCZOS to 500×500 then LANCZOS to 64×64; uint8 gray and `(gray >= 128) * 255` binary. Includes `load_t1_candidates()`, `validate_t1_candidates()`, `load_train_picture_mapping()`, list helpers, and a guarded FreeType-2.14 fallback (see edge cases below). |
| Candidate build/validation CLI | `siclink_lab/scripts/build_t1_candidates.py` | Renders 3,048 first table chars + 40 rare extras, validates against the 2,748 official training pictures via exact hashes and binarised IoU matrix + rectangular Hungarian (`linear_sum_assignment`), derives the 300 unseen table chars, saves the assets and JSON validation report. |
| Tests | `siclink_lab/tests/test_day10.py` | 13 new tests (108 total after Day 10): recipe/floor centering, threshold 128, unclipped descender bbox, pixel-perfect reproduction of training pictures, multiprocessing determinism, FreeType fallback reproduction, IoU matrix known values, 340 candidate count/uniqueness/kinds, no training-char overlap + exact 300 complement, all 40 rare chars in file order, pixel-exact mapping for all 2,748 pictures, saved-candidate renderer agreement, tampered-asset rejection. |
| Report mirror | `reports/day10_validation.json` | Copy of `assets/t1_validation_report.json` kept in the repo for review/commit. |

### Exact recipe and explicit rounding choices

For one character:

1. `font = ImageFont.truetype(SourceHanSansSC-Regular.otf, 1600)`.
2. Measure the **unclipped** ink bbox by drawing the character on a padded
   `4000×4000` probe canvas at `(pad=1000, 1000)` and subtracting `pad` from
   `Image.getbbox()`. (Drawing the probe on a 2000×2000 canvas clips five
   descenders at y=2000; see below.)
3. Centre the ink bbox on the real `2000×2000` canvas with integer floor
   offsets: `x = (2000 - (right - left)) // 2 - left`,
   `y = (2000 - (bottom - top)) // 2 - top`. Draw with
   `ImageDraw.text((x, y), char, font=font, fill=255)` on black.
4. `canvas.resize((500, 500), Image.LANCZOS).resize((64, 64), Image.LANCZOS)`.
5. Gray output = uint8 64×64. Binary output = `(gray >= 128).astype(uint8) * 255`.

### Two edge cases resolved (no silent approximation)

1. **Ink bbox clipping (5 training glyphs).** A 2000×2000 probe drawn at `(0,0)`
   truncates the ink bottom to 2000 for `蛋` (real bottom 2004), `茧` (2006),
   `蚤` (2003), `斯` (2009), `宽` (2009). That first attempt reproduced only
   2,743/2,748 training pictures (min IoU 0.9370, max abs diff 35). Using the
   unclipped padded probe above reproduces all **2,748/2,748** pixel-for-pixel.
2. **FreeType 2.11 `raster overflow` (2 training glyphs).** Host Pillow 9.0.1 /
   FreeType 2.11.1 raises `OSError('raster overflow')` when rasterising `叼` and
   `照`. `glyph_render.render_glyph_gray` catches only this error and renders
   those two glyphs in a subprocess through the newer FreeType 2.14.2 bundled
   in `/snap/core26` (`/snap/core26/current/lib64/ld-linux-x86-64.so.2` +
   `/snap/core26/current/usr/lib/x86_64-linux-gnu/libfreetype.so.6`). Both
   glyphs are training characters and this fallback reproduces their official
   training pictures pixel-for-pixel. As an extra check, a full build of all
   3,088 characters under FreeType 2.14.2 (no host path) produced identical
   `chars`/`images_gray`/`images_bin`/`kind`/`is_table`/`table_indices`/
   `metadata_json` candidate arrays and identical mapping arrays to the host
   build; only environment/path/timing fields in the report differed.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`.

```bash
mkdir -p siclink_lab/reports/day10_logs

# Render 3,048 task chars + 40 rare chars, validate, write assets + report:
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1 $PY \
  -m siclink_lab.scripts.build_t1_candidates --jobs 16 \
  2>&1 | tee siclink_lab/reports/day10_logs/build.log

# Day-10 tests:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -m unittest \
  siclink_lab.tests.test_day10 -v \
  > siclink_lab/reports/day10_logs/tests_day10.log 2>&1

# Full suite (108 tests):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day10_logs/tests_all.log 2>&1
```

Environment: Python 3.10.12, Pillow 9.0.1, FreeType 2.11.1 (host) / 2.14.2
(fallback), NumPy 2.2.6, SciPy 1.15.3. Font SHA-256
`f1d8611151880c6c336aabeac4640ef434fa13cbfbf1ffe82d0a71b2a5637256`,
reported version `Version 2.005;addfeatures 5.0.0b21`. Table list SHA-256
`668f69e856c357157720ab5a6f8644dca8a253b439772f92cd762b186a53b421`
(8,105 entries); `t1_extra40.txt` SHA-256
`de89f9dc5e67b62de04b942f5c3f0f93036f291daaa980ed74b9c8465a3de4d0`.

## Results (actual)

### Render + training-bank validation

Timings from `reports/day10_logs/build.log` (`--jobs 16`):

- Render all 3,088 glyphs: **19.66 s** (`shape=(3088, 64, 64)`).
- Exact hash check: **0.13 s**.
- Binarised IoU matrix `(2748, 3048)`: **0.24 s**.
- Rectangular Hungarian (`linear_sum_assignment(-iou)`): **0.10 s**.
- Total build/save/report: **20.40 s**.

| Metric | Actual value |
|---|---:|
| Training pictures | 2,748 |
| Exact pixel matches vs training bank | **2,748 / 2,748** |
| Exact binarised matches vs training bank | **2,748 / 2,748** |
| Unique pixel keys in bank / rendered 3,048 | 2,748 / 3,048 |
| Hungarian assignments (unique columns) | 2,748 (2,748) |
| Hungarian agrees with exact-pixel map | 2,748 / 2,748 |
| Matched IoU min / mean / max | **1.0 / 1.0 / 1.0** |
| Matched max abs pixel diff max / mean | **0 / 0.0** |
| Pairs with any pixel difference | **0** |

### Candidate set

- First 3,048 table entries end at `剿` (index 3,047, 0-based); the 300
  unmatched entries are exactly the first 3,048 minus the 2,748 matched chars.
- `t1_extra40.txt` has exactly 40 unique rare/composite chars; all 40 are
  present, none overlaps the 300 missing table chars or the 2,748 training
  chars. (12 of the 40 happen to appear later in the full 8,105-character list,
  e.g. `圭`, `屾`, `杲`, but none is in the first 3,048 training-task list.)
- Total candidates: **340 unique single characters** = 300 table (list order) +
  40 rare (`t1_extra40.txt` order). Candidate order documented in asset metadata
  and loader docstring.
- `overlap_candidates_vs_training_chars = []`.

Missing 300 table chars (in table order):
`三工土士寸大上小口山巾千川夕广门弓子女马丰王开井天夫元云专木五不犬歹友尤车巨牙屯戈止少曰日中贝内水见牛手气毛壬夭长斤反父今月氏勿六文方火斗户心尺丑巴予玉未末示正甘世古丙石戊龙平东业目且甲申电田由央兄皿生矢失乍禾丘白瓜令用册鸟主立玄半头穴必弗出皮刑耳亚朴西而页匠夹轨此劣当虫屹帆朱廷乒乓臼自行舟全会肋冰亦刘交衣产亥羊关米宇导阳奸妈羽买驮纪巡弄麦韧汞均壳却芙歼肖县邮财针伴皂龟饭系状亩疗序辛没沁评祀迟纲玩表抵枪雨矿奈非些果忠鸣罗账垂的征所爸乳朋鱼备盲闸卷怜宜审衫建录屈弥弦拷项甚革荒故歪厘砚韭战盼显拜矩牲秋竿鬼盆狠峦将施闻养觉穿说屎费孩盈哥毙胸离兼烘掷崖悠廊涮悼蒋棘凿掌蜒筝就疏嫂缓斟蓬督跪遣罩解煎誉褂谬`

### Saved assets (outside git repo, on disk)

Located in `/work/2026/guotianhang/siclink/assets/`:

- `t1_candidates_340.npz` — 2,799,078 bytes, SHA-256
  `aa97efc935d30b30d120c6fc21b2c2d41bb0d282aec1da9d2f2c36ab899a1de2`.
  Fields: `chars` (340, `<U1`), `images_gray` `(340, 64, 64)` uint8 exact
  renders, `images_bin` `(340, 64, 64)` uint8 0/255, `kind` (`table`×300 then
  `rare`×40), `is_table` bool (340,), `table_indices` int32 (340,; 0-based
  table index for table chars, `-1` for rare), `metadata_json`.
- `train_picture_to_char.npz` — 61,910 bytes, SHA-256
  `2c4932a3f58c33e3cef9280d744782a9173507eba1ffd2ab7b4298ebd129433c`.
  Fields: `picture_index` 0..2747, `chars` (2748,), `table_index` (2748,),
  `iou` (2748, all 1.0), `max_abs_diff` (2748, all 0), `missing_chars` (300,),
  `missing_table_indices` (300,).
- `t1_validation_report.json` — full validation JSON (mirrored to
  `siclink_lab/reports/day10_validation.json`, committed).

Loader API:

```python
from siclink_lab.glyph_render import load_t1_candidates, load_train_picture_mapping
cands = load_t1_candidates()      # validates count/uniqueness/binary consistency
maps = load_train_picture_mapping()
# cands["chars"][:300] + cands["chars"][300:] == table-missing + t1_extra40 order
# cands["images_gray"], cands["images_bin"]: (340,64,64) uint8
```

### Tests

- Day-10 suite: **13 tests, OK in 2.90 s**
  (`reports/day10_logs/tests_day10.log`).
- Full suite: **108 tests, OK in 218.3 s**
  (`reports/day10_logs/tests_all.log`).

## Limitations / notes

- Assets are saved in the sibling `assets/` directory as requested, so they are
  outside the `siclink_lab` git repository and not committed (kept on node);
  code, tests, report, and report mirror are committed.
- The exact generator uses host FreeType 2.11.1 for 3,086 glyphs and the
  FreeType 2.14.2 fallback only for `叼`/`照` (host raster-overflow bug). The
  fallback reproduces both official training pictures pixel-for-pixel, and the
  full FreeType-2.14.2 build matched all candidate/mapping arrays; still, this
  fallback depends on `/snap/core26` being present when rebuilding on node03
  (overridable with `SICLINK_ALT_FREETYPE_LOADER` / `SICLINK_ALT_FREETYPE_LIBDIR`).
- The 340-candidate order is our canonical order, not the hidden test row order
  (test rows are shuffled); downstream inference must use this documented dict
  order consistently for score columns and images.
- No test data was read for this task beyond file listings; no training,
  submission, or upload was performed.
