# Task 4 response-model 重训记录（2026-12-27）

> 状态：第一轮训练与 held-out 验证完成；部分 MBR 验证因 mu01 SSH 隧道中断尚未回读；还未生成实提交。
> 所有数字均为 local validation 或对应日志；hidden Task 4 需另行提交确认。

## 0. 为什么重训

110.87374 主要是公开解法 `moranzavdi/siclink-all-four-tasks-lb-110-87` 的复现。其 Task 4 响应模型约 34.4 OCF，占约 17 分；作者也明确说 response model 是 Task 4 的瓶颈。既然还有算力，我们尝试不直接接受公开答案，而是用公开 `source_code.zip` 从头复现并改进 Task 4 的 response model + candidate search。

工作目录（集群 node03）：

```
/work/2026/guotianhang/siclink/moranzavdi_repro/
  work/                 ← /tmp/siclink260 指向这里
  logs/
  this_work/scripts/exp260_task4/
```

原始公开目录：`/work/.../new_dec25/public_task4/four_tasks_data/source_code`（Apache-2.0；`HOW_TO_RUN.md`、`exp260_task4/` 等）。

---

## 1. 特征与数据

`exp260_task4/feats.py` 原本写死 `/path/to/earlier_work/data`；我们只改了数据路径，使其指向 2026-12-25 的新比赛数据：

- 训练：`.../siclink_chinese_character_decoding_dataset/train/{mice1,mice2}/session{1..4,6}.npz`
- 测试：`.../test/task1`（session 1–4）与 `test/task4`（session 6）

对 `mice1, mice2` 分别跑 recording 1,2,3,4,6，生成 10 个 `f_*.npz` 缓存：

- mice1：`tr [2748, 5, 1500]`, `te [300, 20, 1500]`
- mice2：`tr [2748, 5, 816]`, `te [300, 20, 816]`
- 12 个平滑时间步（38–245 ms），`count^0.75`，training trial 的 per-unit/step z-score
- 10 个文件合计约 0.9 GB

---

## 2. 直接 hard-train session6：失败

先尝试 `core.py` 直接训练，不使用 clean targets：

```
核心参数：epochs=60, hold=8, part=0, seed=0..7（8 张 4090 并行）
```

输出 `core_h0.pt..core_h7.pt`；每 seed 约 4.5–5.3 min。

最终 held-out 的“explained”分数（new session = session6；other = recordings1–4）：

| seed | new session (mice1, mice2) | recordings1–4 (m1) | recordings1–4 (m2) |
|---|---:|---:|---:|
| h0 | 0.046, −0.697 | 0.251 | 0.413 |
| h1 | 0.077, −0.665 | 0.286 | 0.449 |
| h2 | 0.072, −0.593 | 0.268 | 0.436 |
| h3 | 0.025, −0.682 | 0.266 | 0.403 |
| h4 | 0.064, −0.589 | 0.276 | 0.428 |
| h5 | 0.065, −0.624 | 0.267 | 0.415 |
| h6 | 0.077, −0.570 | 0.284 | 0.413 |
| h7 | −0.020, −0.878 | 0.259 | 0.397 |

结论：**直接 hard-train 不能泛化到新的 session6 的 held-out 字符**。它甚至不如常数均值（explained 为负）；不能用于 Task 4。

---

## 3. cleaned session6 targets：关键修复

`clean.py` 的 idea（公开源码自带）：session6 每字符只有 5 repeats，而 recordings1–4 每鼠有 16 repeats。用 recordings1–4 的 **measured responses** 对 session6 做跨 recording 的 10-fold ridge 预测，再按方差把预测与 session6 measured mean 混合：

```
clean.py mice1   # ~251 s
clean.py mice2   # ~98 s
```

输出 `t_mice1.npz`, `t_mice2.npz`（`y`, `V`, `W`, `w`, `held`）。

我们读到的结果：

| mouse | 仅 own mouse | both mice | both alike | check explained | 实测均值 weight | effective repeats |
|---|---:|---:|---:|---:|---:|---:|
| mice1 | 0.097 | 0.139 | **0.141** | 0.157 | 0.20 | 5.20× |
| mice2 | 0.216 | 0.243 | **0.244** | 0.221 | 0.16 | 5.95× |

随后同样 4 个 seeds 重训 `core.py`，加 `clean=1`：

```
CUDA_VISIBLE_DEVICES={0..3} python core.py tag=c{i} epochs=60 seed={0..3} hold=8 part=0 clean=1
```

最终 held-out explained：

| seed | new session (mice1, mice2) | recordings1–4 (m1) | recordings1–4 (m2) |
|---|---:|---:|---:|
| c0 | 0.439, 0.501 | 0.218 | 0.311 |
| c1 | 0.443, 0.510 | 0.275 | 0.374 |
| c2 | 0.440, 0.507 | 0.245 | 0.332 |
| c3 | 0.440, 0.499 | 0.235 | 0.292 |

和直接 hard-train 相比，new session explained 从“约 0 / 负数”变成 **0.439–0.443 / 0.499–0.510**，与公开作者说的“约一半可解释”一致。

---

## 4. 4-model ensemble 与 practice pool

### 4.1 ensemble

对 c0–c3 各跑：

```
python predict.py poolx pc{i} c{i} 0
```

`predict.py` 每个 model 做 `0.5 * own_pred + 0.5 * (ridge on features)`，并在 held-out 上报告：

| tag | mice1 explained | mice2 explained |
|---|---:|---:|
| pc0 | 0.463 | 0.529 |
| pc1 | 0.464 | 0.532 |
| pc2 | 0.463 | 0.532 |
| pc3 | 0.463 | 0.528 |

四个模型的预测量平均后得到 `e_mice1_6avg.npz` / `e_mice2_6avg.npz`（`pred` shape `[288102, 1500]` / `[288102, 816]`）。

### 4.2 practice image 池（288,102 张）

1. **font 图**：用 `SourceHanSansSC-Regular.otf`（1600 px → 500 → 64）渲染 `table_chars.txt` 全部 8,105 个字符；8 进程 ~52 s。
   - 渲染成功 8,099 个；6 个字符在 Pillow 9.0.1 下出现 raster overflow 被跳过。
   - 2,746 张与训练 pictures 完全相同；按 `tobytes()` 去重。
2. **base pool**：2,748 training pictures + 5,353 张 font extras = **8,101**（再临时加 1 张零图作 pool2 的 kind2 占位，满足其代码路径）。
3. **扩增**：运行公开 `pool2.py`（默认 `variants=110000`, `halves=110000`, `thirds=40000`）：
   - 110,000 张仿射/粗细变形（kind4）
   - 110,000 张半字重组（kind5）
   - 40,000 张三字重组（kind6）
   - 20,000 张随机笔画（kind7）
   - 输出 `poolx.npz`，**288,102** 张，1.1 GB
   - `kind` 计数：`[2748, 5353, 1, 0, 110000, 110000, 40000, 20000]`
4. **近邻泄露检查**：font extras 与所有 training pictures（也即 check 所在集合）的最小 binary Hamming 距离是 **77**；没有 ≤12 的近邻（公开 `pool.py` 的阈值）。所以 held-out check 没有因 font 复制而泄露。

> 遇到的工程问题（均已修掉）：旧 Pillow 9.0.1 没有 `Image.Resampling`，需改 `Image.LANCZOS`；`pool2.py` 需要 kind2 非空；`ocfdiff.fast` 的 `import src.ocf.score` 需要把 participant package 的 `src` 链接进脚本目录；`mbr.py` 的 `oof=0` 原先会被当作 truthy，需保留 False 分支；SSH 隧道在 17:12 左右再次掉线。

---

## 5. Held-out 验证结果（343 characters）

与训练时相同 split：`np.random.default_rng(9).permutation(2748)[:343]`。用 `dec.data(mouse, 6, 'avg', M=300)`，`shr=.5`，然后用官方 OCF。候选池中排除 held 的 343 张图片。

### 5.1 不乘 practice-kind 权重，直接 likelihood 选 best practice

| 指标 | mice1 | mice2 | 平均 |
|---|---:|---:|---:|
| mean OCF | **39.574** | **30.224** | **34.899** |
| median OCF | 35.786 | 26.666 | — |
| 用到的 kind 分布 | `[23, 46, 0, 0, 89, 154, 27, 4, ...]` | `[17, 23, 0, 0, 117, 142, 36, 8, ...]` |  |

作为对比，公开作者的 validation 报告是：

| 方法 | mice1 | mice2 |
|---|---:|---:|
| Closest image of their practice set | 33.2 | 24.9 |
| 最终 drawing network | 38.0 | 30.5 |

**我们单纯用 likelihood 的 best-practice** 已经达到 39.57 / 30.22；而且约 80–88% 的选中候选来自重组/变体（kind4–7）。这暗示公开 `final_g.sh` 的 `kinds` 权重（下述）可能压低了这些候选。

### 5.2 使用公开 `kinds` 权重时

公开 `final_g.sh` 的：

```
K=1,1,1,.5,.05,.1,.1,.1,0,0
```

把 kind4 的候选权重降到 0.05，kind5–7 是 0.1。此时 `mbr.py` 的 `start=best` 在 mice1 上只能得 **33.05 OCF**，和公开报告的 33.2 很接近。

随后 `mbr.py` 的 MBR（temp=1 / 2，steps=60，n=24，lr=.15，M=300，rep=5，oof=0）在 mice1 上：

- temperature 1.0：start 33.05 → **37.58**
- temperature 2.0：start 33.05 → **38.55**

### 5.3 正在跑、尚未回读

- 在 `K=1,1,1,1,1,1,1,1,1,1`（**uniform**，不压变体）下启动了两只鼠的 mbr 验证（GPUs 2,3；temp=1,2；其余同上）。
- 这时 mu01 SSH 隧道于约 17:12 断开，尚未读取结果；进程应该还在 node03 上。
- 此前 weighted mice2 的一个 mbr 进程因 `src` import 错误在 official scorer 处崩溃；重跑后在隧道恢复前也未回读。
- 状态：**待验证，不是已确认的提升**。

---

## 6. 下一步

1. SSH 恢复后读取 uniform-K MBR 的 check OCF，确认是否随 unweighted best-practice 一起提升。
2. 选择最好的 `temp`（公开最终是 mice2=2，mice1=3.5；我们可能按 validation 重新选）。
3. 用 `mbr.py ... test=1 rep=20` 生成两只鼠各 300 张新 Task-4 图（共 600），组装 30,800 行，并通过官方 adapter。
4. 在 2026-12-28 08:00（北京）后的额度提交验证；只有 Public LB 超过 110.87374 才更新最佳。
5. 若 uniform-MBR 不如 baseline，至少也可提交 unweighted best-practice 候选做 A/B；它已有 held-out 的 **39.57 / 30.22** 作为依据。

## 7. 复现命令（主要）

```bash
# 特征
cd /work/2026/guotianhang/siclink/moranzavdi_repro/this_work/scripts/exp260_task4
for m in mice1 mice2; do for j in 1 2 3 4 6; do python feats.py $m $j; done; done

# baseline response
for s in 0 1 2 3 4 5 6 7; do CUDA_VISIBLE_DEVICES=$s python -u core.py tag=h$s epochs=60 seed=$s hold=8 part=0; done

# clean targets + 4 clean seeds
python clean.py mice1
python clean.py mice2
for s in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$s python -u core.py tag=c$s epochs=60 seed=$s hold=8 part=0 clean=1; done

# 288k pool + 响应预测
python predict.py poolx pc{i} c{i} 0

# held-out baseline / MBR（示例）
python -u mbr.py mice1 avg poolx 1,1,1,1,1,1,1,1,1,1 best M=300 shr=.5 rep=5 temp=1,2 steps=60 n=24 lr=.15 oof=0
```

关键结果文件：`core_c0..c3.pt`、`e_mice{1,2}_6pc0..3.npz`、`e_mice{1,2}_6avg.npz`、`poolx.npz`。
