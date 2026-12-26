# v1.9.3 · 06.0.5 频率优先完整高斯求解器

[冻结协议](../../../../configs/research/route-b/v193-step0605/protocol.json) · [06.0.4 交接](../v193-step0604/decision.json) · [准入决定](decision.json) · [归档指纹](SHA256SUMS)

**全秩递归通过，可以用精确高斯目标进入 06.0.6 的工程验证。** 适用范围是两天等臂 TDC II，XYZ2、每天 395 频点的 4,740 实维以及已验收的 60 维投影。固定秩截断和共享基底仍按近似证据管理。90 天和其他轨道的生产验收留在后续阶段。原 LC5.9 正式采样、P6.6.6 长链继续暂停，独立物理确认流仍封存。

## 同一因子提供的操作

沿用 06.0.4 的已验收固定 Hann 变换，按频率、天、实部与负虚部、稳定 XYZ 通道重排，保存正反排列。每个频点的 12 个实坐标保留在同一叶块。树分成 16 个连续叶块，叶宽上限 32，叶子用精确 Cholesky。候选点再做精确对角平衡，求值时恢复其行列式。固定窗和已有 XYZ 基底的雅可比分开记账。

父节点先用实际子因子白化交叉块，保留奇异方向的正负组合，用同一树执行白化、伴随、逆变换、批量求解、协方差作用、二次型和归一化密度。行列式递推用稳定的 log1p。全秩保留所有方向，截断分解记录各节点的首个舍弃值、全尾谱、填充率、因子空间及耗时。奇异值达到 1 时明确拒绝。未加对角扰动，未删观测坐标。[共享入口](../../../../src/sgwb_diffusion/likelihoods/tdcii_frequency_gaussian.py) · [频率树](../../../../src/sgwb_diffusion/likelihoods/tdcii_frequency_tree.py)

## 验收分母和全秩证据

四种树分别复核 LC5.4 的 26 个固定点、64 条公开 G 观测、171 个近点对和 154 个远点或压力点对，共 20,800 个似然差。三条退化方向各复核三个原步长。另把公开开发 G/P 配对固定在相同观测上，复算三个登记候选。它们用于同目标接口诊断。

4,740 维全秩树在所有点的原协方差方程最大相对残差为 2.36e−15，原协方差白化最大相对残差 1.93e−15，二次型最大差 3.46e−11；同矩阵绝对密度最大差 2.91e−11 nat，实测对数行列式差为零。稳定的近邻比在原协方差坐标先做差，再使用中心树变换。60 维另把叶宽缩到 1，使全部 26 个点都经历四次递归合并，最大同矩阵绝对密度差 9.09e−13 nat。

计入同矩阵 Cholesky–LU 和历史独立重建的误差后，全秩结果的近点最大误差为 9.48e−8 nat，远点最大误差 2.19e−6 nat，RMSE 为 3.16e−7 nat，方向得分误差 1.46e−5 nat/u，尺度化曲率误差 0.0095902。曲率门槛是 0.01，主要预算由历史独立重建的差异占用。26 套全秩验证含稠密参考与中心相对解，本机总耗时约 433 秒，单次树因子分解中位数约 4.43 秒，因子数组约 171 MiB。共享批量接口另测试两条观测和四个模板。在病态原坐标中，辅助回代的相对残差为 8.68e−10，同一批解与稠密结果的相对差为 3.83e−14。后续模板投影需保留固定窗和平衡坐标。[全秩分解](full/tree-run.json) · [小维对照](known-answer/known-answer-60d.json) · [共享接口](interface-audit.json)

## 截断与固定共享基底

解析结构上界逐层传播。每个父节点先在两个子块白化坐标下，以子块误差和舍弃谱范数构造 2×2 范数包络，再除以父节点保留耦合的最小特征尺度。累计界与稠密逐点差、舍入和参考不确定度分别记录。若相对结构界达到 1，保留该点及失去上界的参数对，不改分母。误差预算按两个端点及三个方向的差分系数传播。

按冻结门槛，近、远最大误差各不得超过 0.1 nat，方向得分不得超过 0.05 nat/u，尺度化曲率不得超过 0.01。下表已计入同一参考误差预算。

| 树 | 点对 RMSE（nat） | 远点最大误差（nat） | 方向得分最大误差（nat/u） | 最大尺度化曲率 | 全局结构上界 η | 判定 |
|---|---:|---:|---:|---:|---:|---|
| 全秩 | 3.16e−7 | 2.19e−6 | 1.46e−5 | 0.0095902 | 0（精确算术） | 通过 |
| 秩 24 | 0.04741 | 0.40195 | 0.18990 | 0.0648068 | 1.60057 | 未通过 |
| 秩 48 | 0.002468 | 0.02808 | 0.01647 | 0.0114475 | 0.07956 | 未通过 |
| 秩 96 | 0.0001085 | 0.001005 | 0.0005884 | 0.0100632 | 0.002299 | 未通过 |

秩 96 的实测点对差达标，含参考误差的曲率仍超门槛，其保守全局远点对误差上界为 17.08 nat。秩 48 的保守远点上界为 625.75 nat。三个截断因子对各自表示的协方差求解均通过，换回完整协方差后可见相应的改变。截断树因子约 14.2、17.7、24.6 MiB。逐节点尾谱以无损 gzip 归档，独立查验器同时支持普通 JSON 和 gzip。[逐项误差预算](error-budget.json) · [秩 24](rank24/tree-run.json.gz) · [秩 48](rank48/tree-run.json.gz) · [秩 96](rank96/tree-run.json.gz)

固定共享基底另外用一个独立开发锚点训练，逐分界两侧各两个频点的近场项精确保留。候选因子仅在紧凑的近场与投影核内做 SVD，最大阶数由 2,364 变为 144。所有 26 个候选的近场条目均闭合，远点最大误差 3.646 nat、方向得分 2.941 nat/u、尺度化曲率 0.496，未通过。实测树因子的中位时间约 0.344 秒，制备稠密协方差、离线估计残差的时间另列。当前使用已验证的稠密输入，5.55% 是近场与小核所占的逻辑交叉条目比例，尚未测生产组件的矩阵块访问或端到端降内存。中心和压力点表明主要残差在上层的远频耦合，另做的四点锚点度量试验也未通过。[共享基底](projected/projected-screen.json) · [四点探索](metric-basis-exploratory.json)

## 复算

使用已有 Triangle、NumPy、SciPy 环境并在仓库根目录执行。使用 06.0.4 构建并核验过的 27 份稠密文件目录，约 4.5 GiB。全秩先通过，截断随后运行。这里设置两线程以复现固定窗浮点指纹。以原始归档完成轻量预算重放时无需大型稠密文件。

```sh
export PYTHONPATH=src:external/triangle-simulator:scripts/research/route-a:scripts/research/route-b
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
s=scripts/research/route-b
physical=/path/to/verified/0604/physical
out=$(mktemp -d)
python "$s/run-tdcii-v193-step0605-tree.py" --physical "$physical" --out "$out/full"
for rank in 24 48 96; do
  python "$s/run-tdcii-v193-step0605-tree.py" \
    --physical "$physical" --out "$out/rank$rank" --rank "$rank" \
    --full-receipt "$out/full/tree-run.json"
done
python "$s/verify-tdcii-v193-step0605-budget.py" --full "$out/full/tree-results.npz" \
  --rank24 "$out/rank24/tree-results.npz" --rank48 "$out/rank48/tree-results.npz" \
  --rank96 "$out/rank96/tree-results.npz" --out "$out/error-budget.json" --details "$out/error-budget.npz"
python "$s/audit-tdcii-v193-step0605-known-answer.py" --physical "$physical" --out "$out/known-answer"
python "$s/audit-tdcii-v193-step0605-interface.py" --physical "$physical" --out "$out/interface-audit.json"
python "$s/compare-tdcii-v193-step0605-projected.py" --physical "$physical" --out "$out/projected"
python "$s/verify-tdcii-v193-step0605-release.py" --manifest
```
