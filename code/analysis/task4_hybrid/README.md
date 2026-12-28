# SiClink Task 4 改进实验

**已于 2026-12-28 08:00 北京提交**　`submission_t4_m1_hybrid_vote.zip`

这份离线候选以团队已准备的 Day 28 方案为对照。保留 Task 1–3 和第二只鼠的预测，改动第一只鼠的 300 行。对照 110.87374 的旧提交，Task 4 共 600 行不同。原提交包和模型缓存未改动；12-27 21:54 北京起，08:00 的自动提交已从 4.3 原候选切换到本候选。**2026-12-28 08:00 北京提交，ref 60582522，Public LB 109.52413**（比 110.87374 低 1.34961）。不同方案的本地差值不能直接当作榜单增益。

## 结果

固定四个 clean 编码器、公开类别权重、温度 2、60 步、每步 24 个样本、学习率 0.15。第一只鼠用 1,214,652 张去重候选，第二只鼠用 548,102 张。采用官方 OCF，越高越好。

| 小鼠与采样种子 | 原校准和单图起点 | 新校准和单图起点 | 新校准和投票起点 | 相对原方案 |
|---|---:|---:|---:|---:|
| 第一只，0 | 35.030 | 35.951 | 36.256 | +1.226 |
| 第一只，17 | 35.086 | 36.187 | 36.586 | +1.500 |
| 第一只，两个种子的得分均值 | 35.058 | 36.069 | 36.421 | **+1.363** |
| 第二只，0 | 26.875 | 27.043 | 26.904 | +0.029 |

第一只鼠在两个种子的五个校准折上均有提升。对每个字先跨种子平均分数，再按字做 10,000 次配对 bootstrap，提升的 95% 区间为 **+0.577 至 +2.145 OCF**。两个种子使用同一批字，没有把样本数翻倍。候选采用种子 0，未按字挑选胜出的图，也没有混合两次绘图。第二只鼠的投票版本相对基线区间为 −0.698 至 +0.740，故保留原图。

按留出字与扩展字体字库最接近图的居中二值 IoU 分组，相似度较低的 171 字从 31.534 提高到 32.585，相似度较高的 172 字从 38.561 提高到 40.235。这是对已知汉字的难度分组，无法替代新造字的测试。

[逐字分数](results/validation.csv) · [复测和分组结果](results/diagnostics.log) · [同种子两鼠对照](results/paired.log) · [原始 288k 消融](results/audit.log) · [精确效用复核](results/exact.log)

逐字分数表中的 `pair`、`vote` 使用种子 0，`repeat`、`vote17` 使用种子 17。每一行对应一个留出字，只有本地 OCF 数值。

### 为什么与旧记录的 41.64 不同

原记录在同一批 343 个字上估计斜率、误差协方差和噪声，又在同一批字上打分。本轮保留原来的模型留出字，进一步对校准做五折交叉拟合，每折用另外四折估计校准量，再评估当前折。原方法和改进方法都按该方式重跑。这里的 35.03 是这个对照协议下的重跑结果。不能直接计算 36.26 与旧记录 41.64 的差值来判断提升。

五折只隔离响应校准。编码器、投影输入和既有预处理缓存均复用，这批字也已用于多次模型选择。所报置信区间没有校正模型筛选和折间依赖。最终测试每字 20 次重复，校准参数由训练集的 343 字估计，验证每字仅有 5 次重复。实际榜单变化未知。

## 实现

1. [retrieve.py](retrieve.py) 在 GPU 上从响应预测计算主成分，保留 300 维。先对斜率做收缩，减少校准样本有限造成的波动。对扣除重复噪声后的模型误差方差，将 35% 原估计与 65% 相邻主成分的平滑估计结合。只在信号较强的方向保留较多残差相关性。验证和测试分别按 5、20 次重复加回噪声方差。
2. [reconstruct.py](reconstruct.py) 按全候选池的后验分布采样 192 次，计算逐像素平均值。初始图用 58% 最优二值候选与 42% 投票结果，之后调用公开的可微 OCF 绘图模块。两个方法共用相同优化计划。投票只在当前样本内部进行。Task 4 不使用呈现顺序。
3. [build_candidate.py](build_candidate.py) 校验原始 110.87374 包的像素哈希，按真实 sample_id 接入两鼠图像，核对第二只鼠与 Day 28 已有文件相同，复读输出后逐行核对。最终包内只有 submission.csv。
4. [t4_ablation.py](t4_ablation.py) 独立复测旧 288k 方案。使用相同的 5 次重复噪声和二值图，去掉类别权重使第一只鼠下降 1.609，第二只下降 1.469。先前观察到的提升同时受灰度与噪声分母影响。
5. [posterior_audit.py](posterior_audit.py) 使用团队算好的精确效用矩阵复核。Task 2 没有可改善的行，Task 3 有 79 行更优，按当前截断后验估计仅增加约 0.00054 总分，因此保持原答案。

## 从现有缓存复现

复现依赖[候选池实验](../../../docs/survey-latest-methods.md)和 [Day 28 候选记录](../../../docs/submission_history.md)中的文件，主要包括 `poolx_union.npz`、`poolx_big.npz`、`e_mice1_6unionavg.npz`、`e_mice2_6bigavg.npz`、`f_mice{1,2}_6.npz`、`final_mice2_g.npz` 和 Day 28 包。使用 [moranzavdi 四任务公开源码](https://www.kaggle.com/datasets/moranzavdi/siclink-four-tasks-data) 的 exp260_task4、[官方 OCF](https://github.com/SiClink/mouse-visual-reconstruction-baseline/tree/main/src/ocf) 与团队原环境。仓库只保留脚本、验证指标和运行日志。比赛数据、候选图、预测缓存、提交包和第三方源码需另行准备。

其中，`reconstruct.py` 调用公开源码的 `draw.py`，`retrieve.py` 扩展了 `dec.py` 的校准方法。公开方法的来源和 Apache-2.0 许可说明见[参考资料](../../../docs/references.md)。分组复核另需 `pool_fullfont.npz`，旧方案消融另需 `poolx.npz` 与两只鼠的 `e_mice*_6avg.npz`。

按[项目目录布局](../../../docs/reproducibility.md)准备数据与 Python 环境。将本目录的 Python 脚本复制到 `moranzavdi_repro` 下的空子目录，并从该子目录运行。`BASE` 指向包含 `moranzavdi_repro`、`new_dec25` 和 `siclink_lab` 的项目根目录。选用空闲 GPU。脚本保护已有输出，重复实验请更换前缀。以下命令使用 Bash。

```bash
set -eu
PY=python
BASE=$(cd ../.. && pwd)
DATA=$BASE/new_dec25/extracted/siclink_competition_files
PUB=$BASE/new_dec25/public_task4
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONDONTWRITEBYTECODE=1

# 第一只鼠，五折验证和一次随机种子复测
$PY reconstruct.py mice1 union pair --methods ref hybrid
$PY reconstruct.py mice1 union vote --methods hybrid --start consensus
$PY reconstruct.py mice1 union repeat --seed 17 --methods ref hybrid
$PY reconstruct.py mice1 union vote17 --seed 17 --methods hybrid --start consensus

# 第二只鼠与配对统计
$PY reconstruct.py mice2 big pair --methods ref hybrid
$PY reconstruct.py mice2 big vote --methods hybrid --start consensus
$PY compare.py 'pair_{mouse}_ref.npz' 'pair_{mouse}_hybrid.npz' 'vote_{mouse}_hybrid.npz' 'vote_mice1_hybrid.npz,pair_mice2_ref.npz'

# 校准方法消融、原方案核对和按字形难度分组
for pair in "mice1 union" "mice2 big"; do
  set -- $pair
  $PY retrieve.py "$1" "$2" "cf_$1.npz"
  $PY retrieve.py "$1" "$2" "check_$1.npz" --test --methods ref --keep 1
done
$PY diagnostics.py

# 生成最终候选。只在本地打包和检查
$PY reconstruct.py mice1 union proposed --methods hybrid --start consensus --test
OUT=submission_t4_m1_hybrid_vote.zip
$PY build_candidate.py "$PUB/submission_moranzavdi_110.zip" proposed_mice1_hybrid.npz \
  ../work/final_mice2_g.npz "$OUT" --day28 "$PUB/submission_day28_task4_m1union_m2big.zip"
$PY "$DATA/kaggle_submission_adapter/convert_to_kaggle.py" --check "$OUT"

# 两项额外检查
$PY t4_ablation.py --exp ../this_work/scripts/exp260_task4 --participant "$DATA/participant_package_en" \
  --pictures "$DATA/siclink_chinese_character_decoding_dataset/train/pictures.npz" \
  --cache ../work --top-k 8 --mode same --out audit288
$PY posterior_audit.py "$PUB/four_tasks_data" --exact "$BASE/siclink_lab/runs/utility/pictures2748_exact.npz"
```

## 文件校验

- [打包校验](results/build.log) 和 [官方验证](results/validation.log) 均通过。本地复验逐张核对了 ID、格式、尺寸和像素摘要。
- 压缩包 SHA-256 为 `ee6ef097f62dac00c32802a5577d398b733c9306e4f3029e91793611cbd36d36`。
- 像素 SHA-256 为 `2d676e55cf3ceb97e3d7b5691e9f960e81a7cf63ba956884f26bc4d3116e0ba2`。不同的 GPU 和软件版本可能造成采样差异。
