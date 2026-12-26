# v1.9.3 · 06.0.4 固定窗预白化与密度守恒

**两天等臂固定窗变换通过，可以进入 06.0.5。** 本项保留每天 395 个频点与 4,740 实维，也独立重建五频点、60 实维的边际。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。独立物理确认流仍封存。

[冻结协议](../../../../configs/research/route-b/v193-step0604/protocol.json) · [06.0.3 交接](../v193-step0603/decision.json) · [准入决定](decision.json) · [证据指纹](SHA256SUMS)

## 可逆变换与概率测度

使用对称 Hann、原始均匀 FFT 网格和日内去均值。对实部及负虚部分别构造余弦和正弦行，分别做 Gram 矩阵及 Cholesky 分解。相同掩码共享因子。有效采样变化时在原网格上限制日窗、按有效采样做行去均值，并重建对应的两套因子。实现用三角求解应用 W，以三角乘法回到原坐标。物理均值、信号模板和数据都用同一个 W。完整合同变换保留跨日、跨通道、实部与负虚部之间的块。

```text
y' = Wy,  C' = W C Wᵀ
log p(y) = log p'(y') + log|det W|
```

报告把 W 的雅可比、已存在的 XYZ 整数基底雅可比、对数行列式、二次型和归一化常数分列。固定窗在全带的 log|det W| 为 −15,028.275657 nat。省去该项会整体移动绝对密度，点对差无法检出这个常数错误。固定锚点与对角尺度由已登记的独立开发参数点构造。窗变换只依赖采样和掩码。

## 无截断核查

- 每种变换核对全部 26 个 LC5.4 参数点和 64 条 G 观测。每种变换和观测尺度各覆盖 171 个近点对、154 个远点或压力点对，合计 20,800 个似然差。全带用中心相对解，在原坐标先对协方差做差，再传播 W。历史重建差与当次双解差同时进入误差预算。
- 三种变换在 60 维的绝对密度误差至多 1.36e−12 nat。全带无截断绝对密度误差至多 5.70e−8 nat，含参考误差的最大点对差为 2.19e−6 nat。三条方向的含预算最大得分误差为 1.46e−5 nat/u，最大尺度化曲率误差为 0.00959015，低于 0.01 门槛。曲率预算主要由独立历史重建差贡献，下一阶段继续用中心相对严格参考复核。
- 全带严格参考在相同稠密矩阵上的 Cholesky–LU 最大参数对差为 5.84e−13 nat。本次物理重建相对旧 LC5.4 参考的最大点对差为 2.17e−6 nat，已单列计入预算。两套参考同样保留周期假设、相干银河前景和有限窗频率关联。[物理重建](physical-reference.json) · [独立核验](physical-verification.json)
- 两套有不同频率及有效采样掩码的小矩阵另用显式 Fourier 行核查。公开四个参数中心的 60 维 G/P 使用同一个固定变换。全带开发配对复用已公开的 06.0.2 G/P 前景，为四个平稳成分派生新随机流，G/P 共用同一平稳实现。这是开发对照，原历史及独立模拟记录保持分列。
- 在全带的附加矩阵作用对照中，病态 Hann 坐标下的任意标准试探向量给出 1.15e−10 的局部相对差。补偿求和复算保留了同量级差异。恢复原坐标后为 1.95e−13，原坐标出发的对应试探误差为 4.18e−13。实部 Hann Gram 条件数约 8.26e8。数值敏感性进入后续求解器检查，固定变换的向量、协方差往返和密度预算分别验收。[窗因子与伴随](transform-audit.json) · [密度分解](density-conservation.json)

## 相同叶宽和秩的压缩诊断

沿频率排序，叶宽上限 32。对 7 个远点或压力点和同一批 64 条 G 观测做完整 21 对比较，每个设置 1,344 个差值。共完成三种变换的 63 次截断分解，并在第 25 点复算三种变换的全秩递归。最大点对误差如下，单位为 nat。

| 固定变换 | 秩 24 | 秩 48 | 秩 96 |
|---|---:|---:|---:|
| 对角缩放 | 4.55264 | 2.34553 | 1.35628 |
| 开发锚点 | 0.261137 | 0.0165833 | 0.000798717 |
| 仅用窗 | 0.401948 | 0.0280801 | 0.00100398 |

固定窗在秩 48 时显著降低这批远点的误差。压缩结果用于 06.0.5 选型。完整求解器还须覆盖 325 对、方向得分、曲率、白化与求解和全局误差界。90 天及其他轨道的物理生产验收留在后续阶段。[分块节点与误差](compression-screen.json)

## 复算命令

在仓库根目录使用已有 Triangle、NumPy、SciPy 环境。物理重建产生约 4.5 GiB 的临时稠密文件。本机完整重建及原密度双解耗时 333 秒，峰值常驻内存约 3.56 GB。GitHub 归档矩阵指纹、用于独立复算的紧凑数组与代码。

```sh
export PYTHONPATH=src:external/triangle-simulator:scripts/research/route-a:scripts/research/route-b
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
run_dir=$(mktemp -d)
s=scripts/research/route-b
python "$s/build-tdcii-v193-step0604-physical.py" --out "$run_dir/physical"
python "$s/verify-tdcii-v193-step0604-physical.py" --physical "$run_dir/physical" \
  --verify-matrix-files "$run_dir/physical" --out "$run_dir/physical-verification.json"
python "$s/verify-tdcii-v193-step0604-density.py" --physical "$run_dir/physical" --out "$run_dir/density"
python "$s/verify-tdcii-v193-step0604-transform.py" --covariance "$run_dir/physical/cov-0.npy" --out "$run_dir/transforms"
python "$s/compare-tdcii-v193-step0604-compression.py" --physical "$run_dir/physical" --output "$run_dir/compression"
python "$s/verify-tdcii-v193-step0604-release.py" --manifest
```
