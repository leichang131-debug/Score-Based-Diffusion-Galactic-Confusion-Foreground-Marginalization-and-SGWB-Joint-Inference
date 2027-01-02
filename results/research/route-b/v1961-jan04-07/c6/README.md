# C6.2a 两天全带当前库独立参考

本轮将 v1.9.6.1 允许的当前库参考单独登记。坐标沿用两天等臂、每日 395 频点、共 4,740 实维的 XYZ2 全带，观测沿用原 64 条 G 与两条已开放 G/P。只读开发 A 当前源库，没有生成物理观测。B 使用同一对冻结模型头 2612930742、2612930743。

[当前库协议](../../../../../configs/research/route-b/v1961-jan04-07/c6/protocol.json)绑定九个开发 A 源库指纹、直接物理组装、白化输入、模型头、原数值收据及两次压力试验的失败记录。本轮沿用固定 5/16 阻尼候选。验收旧候选前，依原验收器独立重放其 30 节点收据，验收 JSON 和配对数组均逐字节相同。每点重新直接组装原协方差，不经候选缓存，独立重建原正对角 Cholesky 因子和 66 列白化。其协方差、Cholesky 和观测白化指纹均须与对应的原候选收据一致。

## 参考与分母

本轮用原 Cholesky 白化和 BLAS DTRSM 两种三角求解核对同一坐标，再用带主元 LU 独立分解同一平衡协方差。用标量归约重算二次型、行列式和 XYZ 的绝对对数密度，B 头的修正用显式正态分量公式重算。LU 的 B 项在经核对的原三角坐标求值。三条参考共享同一物理矩阵。矩阵分解和似然归约的对照检查的是数值误差。

节点 19、25 先行验收。总分母是 26 个登记节点和 4 个补充压力节点。原 26 个登记节点构成 325 对和每目标 21,450 个似然差，含 171 个近对、154 个远对，单列远对 21→25。每目标核查三个方向、三个步长的 594 个方向与曲率端点。全部有符号偏差先从已存的二进制似然端点独立以 Decimal 计算，再分别取绝对值累加候选与参考、两独立参考差和 B 公式归约差。64 条 G 和公开两条 G/P 分开判定，保留原 (E_0) 定义。

## 验收结果

**当前库 30/30 节点与三个目标均通过。** [归档收据](verification.json)记录逐点及逐目标结果，[配对和差分数组](contrasts.npz)保留所有方向、曲率、参数对及分项误差。

| 量 | 最大误差 | 原门槛 |
| --- | ---: | ---: |
| 冻结候选逐列白化 | 9.81557e−11 | 1e−10 |
| 冻结候选原矩阵代数 | 8.77172e−11 | 1e−10 |
| 双参考参数对差 | 8.34698e−8 nat | 0.01 nat |
| 三目标分组最大配对 RMSE | 2.43935e−8 nat | 0.5 nat |
| 三目标近点／远点最大预算 | 8.18400e−8／8.55071e−8 nat | 各 0.1 nat |
| 远点 21→25 预算 | 5.71600e−8 nat | 0.1 nat |
| 三目标最大方向误差 | 1.40816e−5 nat/u | 0.05 nat/u |
| 三目标最大缩放曲率 | 0.00334817 | 0.01 |

标量归约与显式归一化最大差 2.91e−11 nat。原三角路径与 DTRSM 的 30 个白化指纹逐位一致。LU 与主参考绝对密度最大差 6.57e−8 nat。30 节点分项耗时累计 460.95 秒，压力点按先后执行，余 28 点由两个单线程进程并行。计时用于归档两天参考复算成本。

## 压力试验和历史记录

[上三角参考压力协议](../../../../../configs/research/route-b/v1961-jan04-07/c6/upper-reference-protocol.json)和[原始收据](upper-pressure)保留另一因子算法在节点 25 的失败。上三角因子转置后的白化误差 (1.7300\times10^{-10})，原矩阵作用最大 (1.4631\times10^{-10})，均超过 (10^{-10})。节点 19 通过。该算法止于压力测试。

[LU 代数压力协议](../../../../../configs/research/route-b/v1961-jan04-07/c6/lu-algebra-protocol.json)和[原始收据](lu-algebra-pressure)保留将双参考之一用作全维代数求解器的试验。节点 19 的 LU 原矩阵求解残差在白化坐标中最大 (4.3757\times10^{-10})，补偿复算 (4.3392\times10^{-10})，均超过候选代数门槛。后续使用 LU 的角色限定为 v1.9.6.1 登记的双参考似然。候选的原矩阵代数仍沿用原门槛，并由同一冻结矩阵、白化指纹和原验收器绑定。

[历史收据](../../v1961-d2-variance-pilot/c6-history/README.md)原样保留。历史原件恢复 0/6，原 576 项缩放曲率仍有一项超限，0.01268773385 大于 0.01。该项对应第 38 条 G、方向 2、1/512 步长。本轮仅签收两天当前库数值参考。各保留流继续封存，原 LC5.9 和 P6.6.6 长链继续暂停。

## 复现方法

使用仓库的 Python 3.11、NumPy 1.26.4 和 SciPy 1.13.1，单个进程使用一个 BLAS 线程。设置 `BANK` 指向已经开放且通过指纹检查的开发 A 源库。如本地环境把仓库目录改名，仍可用原 Python 3.11 二进制，并将该环境对应的 `site-packages` 加入 `PYTHONPATH`。没有原库时可用末条命令独立验收已归档端点。复算的运行器路径及协议指纹由收据绑定，节点运行时间按重放机器单列。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
s=scripts/research/route-b
base=configs/research/route-b/v1961-d2-variance-pilot/c6-current/protocol.json
prev=results/research/route-b/v1961-d2-variance-pilot/c6-current
plan=configs/research/route-b/v1961-jan04-07/c6/protocol.json
out=results/research/route-b/v1961-jan04-07/c6
runner="$s/run-tdcii-v1961-c6-strict-reference.py"
w=$(mktemp -d)
python -B "$s/verify-tdcii-v1961-c6-current-panel.py" --protocol "$base" \
  --runner "$s/run-tdcii-v1961-c6-current-panel.py" --raw "$prev/raw" --out "$w/preflight"
python -B "$runner" --protocol "$plan" --bank "$BANK" --preflight "$w/preflight" --out "$w/raw" --nodes 19 25
python -B "$runner" --protocol "$plan" --bank "$BANK" --preflight "$w/preflight" --out "$w/raw" \
  --nodes 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 20 21 22 23 24 26 27 28 29
# Batch output is in "$w/raw". The published archive can be audited without a bank.
python -B "$s/verify-tdcii-v1961-c6-strict-reference.py" --protocol "$plan" \
  --runner "$runner" --raw "$out/raw" --out "$w/independent"
cmp "$out/verification.json" "$w/independent/verification.json"
cmp "$out/contrasts.npz" "$w/independent/contrasts.npz"
~~~
