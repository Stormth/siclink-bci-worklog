# 复现说明 / Reproducibility

本仓库不包含原始比赛数据、第三方 source code 包、模型权重或 `.zip` submission（体积大、数据许可/比赛规则限制）。这里记录如何用公开的 Kaggle 数据与代码重走主要步骤。

## 1. 环境

主要计算在集群 node03 上（8× RTX 4090，约 80 CPU cores）：

- Python venv：`/home/2026/guotianhang/venvs/RL/bin/python`（Python 3.10）
- 关键包：PyTorch (CUDA)、numpy、scipy、scikit-learn 的部分组件、Pillow **9.0.1**、diffusers 0.35.2、kagglesdk
- 访问方式：`ssh -J mu01 node03`（cluster; 经常因 mu01 frp 隧道掉线）
- 数据/工作区：`/work/2026/guotianhang/siclink`

> `code/analysis/` 里的脚本是原始工作路径下的研究脚本，路径需要按你的数据集位置改。它们故意没有 hardcode 任何 token。

## 2. 数据布局

比赛数据解压后（2026-12-25 更新版）：

```
.../extracted/siclink_competition_files/
  participant_package_en/           # official evaluator, DDPM starter
  siclink_chinese_character_decoding_dataset/
    train/pictures.npz              # 2748 training glyphs (64×64)
    train/mice{1,2}/session{1,2,3,4,5,6}.npz
    test/task{1,2,3,4}/...
    task4_release... etc
```

公开解法数据（18.5 MB）：

```
.../public_task4/four_tasks_data/
  answers_task1.npz
  answers_task2 / order_answers_task2.npz
  order_answers_task3.npz
  answers_task4.npz
  reference.npz
  similarity.npy
  order.npz
  source_code.zip.bin             # and unpacked source_code/
  HOW_TO_RUN.md etc.
```

来源与链接见 [references.md](references.md)。

## 3. 重建 110.87374 的 submission

对应 2026-12-27 的提交 ref 60534280。`code/analysis/build_moranzavdi_110.py` 干了这件事：

1. 读 `reference.npz['character']` 的 30,200 个 T1–T3 字符编号：
   - 前 2,720 个索引 `answers_task1.npz['images']` 的 340 个 gallery；
   - 接下来 21,984 个索引 `train/pictures.npz` 的 2748 个训练 glyph（二值化）；
2. 读 `answers_task4.npz` 的 600 张 Task-4 图（按 `ids` 对齐）；
3. 以 `test_task1_pic0..`, `test_task2_pic0..` ... 的顺序写 `submission.csv`，zip 成 `submission.csv`；
4. 期望结果：
   - zip 大小 **8,771,208 B**
   - zip SHA-256 `51eea2789eff57c4e9a6a3552c33b1e5c96430c115cf9fccde0e0172724c6d60`
   - decode 后 pixel SHA-256 `4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6`
   - 行数 30,800，所有图片 64×64。

校验命令（官方 adapter）：

```bash
python kaggle_submission_adapter/convert_to_kaggle.py --check submission_moranzavdi_110.zip
# 应输出：contains 30,800 valid 64x64 grayscale PNGs
```

> 注意：该 zip 里的 `answers_task4.npz` 是公开作者在 2026-12-25 的 Task-4 预测，不是我们独立训练的结果。把它提交只是复现公开 LB；后续 12-27 的重训才是在探索自己的 Task 4。

## 4. 重建 63.03739 的 open63

- 从 Kaggle 下载公开 code dataset `shipeixing/siclink-v10-open-solution-lb-63-03739`（代码在 `assets/63_open_solution`）。
- 按官方 `rebuild_submission.py` 重建（30,200 行旧格式）；得到与公开 submission 相同的像素 SHA `b41c259a…4ed61`，提交得 63.03739。
- Day-20 的 Task-3 Round10.4 复现（自训 v5/v6 → FK → UNet v10 → neuroclip → v10）耗时约 5.35 h，结果 OOF 26.1591（详情见 `reports/daily/siclink_day20_report.md`）。这部分依赖大量模型 checkpoint，本仓库没有打包；只记录方法、OOF 与结果。

## 5. 12-27 的 Task 4 重训（可复现的摘要）

详细命令和数值见 [retraining-2026-12-27.md](retraining-2026-12-27.md)。核心步骤：

```bash
# 1) 将 source_code 复制到工作区，并准备 /tmp/siclink260
cp -r .../four_tasks_data/source_code /work/.../moranzavdi_repro
ln -s /work/.../moranzavdi_repro/work /tmp/siclink260

# 2) 生成 10 个 recording 的特征；feats.py 的 D 指向新数据
for m in mice1 mice2; do for j in 1 2 3 4 6; do python feats.py $m $j; done; done

# 3) 没有 clean 的 base response（仅用于确认失败，不是最终使用）
for s in 0..7: CUDA_VISIBLE_DEVICES=$s python core.py tag=h$s epochs=60 seed=$s hold=8 part=0

# 4) cleaned targets + 4 个 clean seed
python clean.py mice1; python clean.py mice2
for s in 0..3: CUDA_VISIBLE_DEVICES=$s python core.py tag=c$s epochs=60 seed=$s hold=8 part=0 clean=1

# 5) practice pool
#    - 用 SourceHanSans 渲染 table_chars 8099/8105 个字符；8 进程约 52 s
#    - base = 2748 training + 5353 font extras → pool.npz
#    - pool2.py → poolx.npz: 288,102 images
# 6) 288k response prediction
python predict.py poolx pc0 c0 0   # 4 个 seed，各自 GPU；约 45 s per model
# 7) held-out likelihood / MBR
python mbr.py mice1 avg poolx 1,1,1,1,1,1,1,1,1,1 best M=300 shr=.5 rep=5 temp=1,2 steps=60 n=24 lr=.15 oof=0
```

**环境补丁/注意**：

- 旧 Pillow 9.0.1：所有 `Image.Resampling.LANCZOS` 要改成 `Image.LANCZOS`（`pool.py`、`build_font_images.py` 等）。
- `pool2.py` 的 `X = img[kind == 2]` 在无 kind2 时会 reshape error；可以用 1 张占位 kind2 或修改代码处理空集。
- `mbr.py` 的 `oof=0` 在原始代码里会被当作 truthy；需要明确走 False 分支（`False if oof == '0' else oof`）。
- `ocfdiff.fast` 里 `from src.ocf.score import score`，需要在当前脚本目录有 `src` 可 import（symlink participant package 的 `src`）。
- `mbr.py` 写出的验证文件、`e_*`/`vis_*` 都在 `/tmp/siclink260`（约几 GB）；若要重新运行，确保磁盘空间。

## 6. 本地验证协议（Task 4）

- held-out set：`np.random.default_rng(9).permutation(2748)[:343]`（与公开 source 的 `hold=8` 同 split）
- 训练所有 c0–c3 均留出该 343 个字符；`predict.py` 的 own/ridge 回归使用其余训练字符。`dec.data` 的 slope/H/noise 校准使用 held check 的 measured responses（与公开 rehearsal 协议相同），所以这个 343 结果不是完全不使用 check 标签的测试，而是“模型没有见过这些字符，但用其响应校准误差”。
- `dec.data(m, 6, 'avg', 300, .5, None, False)`（在 `mbr.py`/`dec.py` 中）得到 `P`, `Y`, `H`, `noise` 等；likelihood 是 `P` 经 `H Hᵀ + diag(noise²/rep)` 的白化；`rep` 是 query 已平均的 trial 数——343 check 是 5 repeats（`/5`），hidden Task4 是 20 repeats（`/20`）。
- OCF 用 `participant_package_en/src/ocf/score.py` 的 `score(...)`（GPU，batch 64）或 `ocfdiff.fast`；两者一致。
- 这不是官方隐藏评估；它只用于我们内部的模型选择。

## 6.1 一个已更正的 bug

早期的 `code/analysis/t4_check_baseline.py` 在 5-repeat check 上误用了 `/20`，使 best-practice OCF 一度报为 39.57/30.22。正确应为 `/5`；修正后为 33.05/25.98，与公开作者的 33.2/24.9 相符。该脚本已修改，相关文档也已更正。

## 7. 重要检查点/哈希

| 对象 | 值 |
|---|---|
| 110.87 submission zip | 8,771,208 B；SHA-256 `51eea2789eff57c4e9a6a3552c33b1e5c96430c115cf9fccde0e0172724c6d60` |
| 110.87 decode pixel SHA | `4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6` |
| T4-blank probe zip | 7,650,460 B；SHA-256 `dd77f4e977928b9851a4b83c23ec98f6d387f8a4f37a2a0b4dda4793f8451fcf` |
| v1 zip | SHA-256 `06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0` |
| v5 zip | SHA-256 `8ac5a177a1c6f1658cf59c29931340ae13f06a51c5b00a17df97cefd35a51c44` |
| open63 zip | 26,530,767 B；SHA-256 prefix `bf6fb196…ae2e6` |
| Day20 T3 zip | 20,002,790 B；SHA-256 `ba4cbf1474a9927e4e8077b275750fe015b9f087dfe90b4cf389fbae915ee570` |
| Task4 DDPM zip | SHA-256 `0e55d9c2d5ce3fb52835bd4ce2414f9f6b0509a301fd26662ff1f3a6400a080b` |
| 精确实用矩阵 `U` | SHA `de33bb50…321f`（见 Day-14 报告） |

## 8. 本仓库没有的东西

- 比赛原始数据与官方 evaluator 二进制（请从 Kaggle 获取）
- 第三方 source code 的完整拷贝（请从原始 Kaggle dataset 下载；`code/analysis` 只有我们写的小分析脚本）
- 大模型 checkpoint（`core_c*.pt`、`vis_*.npz`、`poolx.npz` 等）与 submission zips（太大；引用哈希即可）
- 任何私有 token/凭据
