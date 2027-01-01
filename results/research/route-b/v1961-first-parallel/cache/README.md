# v1.9.6.1 · C6.2a 压力节点与历史细步长复核

**19、25 两个压力点通过，历史曲率未通过。** [独立验收](decision.json)保留原失败与完整分母。按照[上级约束](../../../../../configs/research/route-b/v1961-first-parallel/protocol.json)及[预先冻结的子协议](../../../../../configs/research/route-b/v1961-first-parallel/cache/protocol.json)，本轮没有把局部改进带入新的 30 节点全量复算，未签发 C6.2a 资格或生产性能收据。仅使用原来公开的 64 条 G 和两条 G/P，未启动新物理观测、模型训练、保留流或链。

## 固定白化坐标与原矩阵

[输入清单](source.json)绑定开发 A 重建库的九项指纹。五个节点逐一重建 4,740 维原始坐标协方差，原始 66 列白化均复现旧 C6.1 归档 SHA-256。复核采用直接组装的原矩阵。C6.1 静态投影缓存与直接组装的逐位一致性单列在[原复验](../../v196-first-parallel/cache/verification.json)中。

用登记的 96 列补偿分块因子和原因子，在同一 XYZ2 顺序、同一对角尺度下构造

\[
L_\eta=L_0+\tfrac{5}{16}(L_1-L_0).
\]

分数在计算前统一固定。原生求解、白化、投影、行列式和二次型使用相同正对角下三角因子。原矩阵探针沿用未另行对称化的平衡坐标，保留原生 BLAS 作用与重构矩阵两组检查，另对直接矩阵作用使用补偿点积，独立检查一次三角残差修正的敏感性。[压力证据](stress.json)包括每条观测和四个探针的误差。

| 节点 | 原生六项最大残差 | 补偿真作用最大残差 | 逐列白化最大相对差 | 投影最大绝对差 | 两头对数比最大差，nat | D/B 最大差，nat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 | 7.5693e−11 | 7.3647e−11 | 5.9675e−11 | 3.8197e−10 | 6.2810e−11 | 1.0420e−8 |
| 25 | 8.7718e−11 | 8.1910e−11 | 9.1842e−11 | 3.6241e−10 | 1.0265e−11 | 7.7417e−9 |
| 上限 | 1e−10 | 1e−10 | 1e−10 | 1e−8 | 1e−7 | 0.01 |

独立混合比公式与候选比值差最多 3.89e−15 nat。两次 96 列补偿分解在本机分别另用 [8.94 秒](input-19.json)和 [8.17 秒](input-25.json)，还需计入组装和原分解。此路径用于精度诊断。两套旧模型头仅检验数值接口。

## 历史第 38 条 G

独立程序以精确有理数从二进制存档值重算 3 方向 × 3 步长 × 64 条 G 的 576 个模板。按原式缩放、逐项取绝对值再加总。仅零基观测 37、方向 2、节点 17/0/18、步长 1/512 超过 0.01。各项均含同一中心，差分系数为 \(2^{18}(1,-2,1)\)。无跨项抵消抵扣。

| 原始或复算路径 | 缩放前曲率 | 说明 |
| --- | ---: | --- |
| LC5.4 存档 | −0.162918091 | 存档在加回中心密度前为 −0.162914515 |
| 06.2 存档 Cholesky | −0.172580788 | 缩放分母为 1 |
| 06.2 存档 LU | −0.172580839 | 绝对贡献 5.0743e−8 |
| 现库原始直接 D | −0.175605774 | 重放与归档一致 |
| 固定阻尼直接 D | −0.175933838 | 预算合计 0.013015798，超限 |
| 现库中心相对 Cholesky | −0.172588702 | 诊断预算 0.009670662 |
| 现库中心相对 LU | −0.172588751 | 对应相对 Cholesky 差 4.9441e−8 |

[逐点密度](point-density.json)对 66 列重做 LU 和三种因子的直接密度。第 38 条 G 的独立标量归约使用 72 位十进制精度，矩阵和三角求解保留 FP64。LC5.4 加回大常数的影响约 3.58e−6，无法单独解释原预算 \(0.009662697+0.003024986+0.00000005074=0.012687734\)。固定阻尼改善原矩阵残差，同时直接密度的跨库曲率项上升至 0.00335305。单独提高最终标量精度仍不可消除该差异。

[中心差分对照](centered.json)固定原中心的白化，先减协方差再作合同变换。记 \(\Delta=W_0(C_i-C_0)W_0^\top\)、\(z=W_0y\)，由 Cholesky 与带主元 LU 分别计算

\[
\ell_i-\ell_0=-\tfrac12\log\det(I+\Delta)+\tfrac12 z^\top\Delta(I+\Delta)^{-1}z .
\]

现库相对求值把跨库项降至 7.9142e−6，低于所余 0.0003372523。这是一个值得后续预注册的计算方向，尚未证明与阻尼白化下的全局归一化目标相容。先对声波谱做差再投影得到 −0.161064，改变了矩阵舍入路径，仅作敏感性诊断。

[历史矩阵身份复核](history-identity.json)从原 Triangle 确定性响应和 218,547 个已登记源重建共同前景矩，分别重放 06.2 和 LC5.4 的平稳协方差组装。与各自历史矩阵 SHA-256 分别匹配 0/3、0/3。哈希差异不能定量解释偏差，复原矩阵无法替代原历史节点。只要原工件不足，就保留原失败。下一步应恢复原矩阵，或单独冻结新域的同中心比值和白化规则并重验全部 D、两头 B、325 对 × 66 列及方向曲率；旧 30 点收据已独立重放并逐字节核对，仅证明旧证据完整。

## 复现

在仓库根目录使用项目 Python 3.11.14、NumPy 1.26.4、SciPy 1.13.1 环境。单独复核只需仓库内的归档。

~~~sh
s=scripts/research/route-b
p=configs/research/route-b/v1961-first-parallel/cache/protocol.json
r=results/research/route-b/v1961-first-parallel/cache
out=$(mktemp -d)
export PYTHONPATH="$PWD/src:$PWD/$s:$PWD/scripts/research/route-a:$PWD/external/triangle-simulator"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B "$s/verify-tdcii-v1961-c6.py" --protocol "$p" --evidence "$r" --out "$out/check.json"
cmp "$r/decision.json" "$out/check.json"
~~~

从头构造时，还需要已签收的重建库 BANK、原始 TDC II 本地目录及 Triangle 环境。临时目录需容纳约 4 GB 的矩阵文件。验收结果的数值判定和脚本哈希可核对，计时随机器和负载变化。

~~~sh
python3 -B "$s/prepare-tdcii-v1961-c6.py" --protocol "$p" --bank "$BANK" --work "$out/work" --out "$out/raw"
for script in run-tdcii-v1961-c6-stress run-tdcii-v1961-c6-point rebuild-tdcii-v1961-c6-history run-tdcii-v1961-c6-curvature
do
  python3 -B "$s/$script.py" --protocol "$p" --work "$out/work" --out "$out/raw" || exit 1
done
python3 -B "$s/verify-tdcii-v1961-c6.py" --protocol "$p" --evidence "$out/raw" --out "$out/new-decision.json"
~~~
