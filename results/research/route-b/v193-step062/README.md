# v1.9.3 · 06.2 两天等臂完整高斯 D 与求解误差

**稠密 D 的工程参考通过，06.3 可以按冻结范围启动模型容量与声波信息检查。** 稠密 D 14/14 窗通过，全秩 Hann 数值解 14/14 窗通过。跨日半径 128 在联合全带的远点和缩放曲率均超限。

[冻结协议](../../../../configs/research/route-b/v193-step062/protocol.json) · [输入收据](input-freeze.json) · [独立验收](independent-verification.json) · [逐点求解证据](solver-witness.npz) · [文件指纹](SHA256SUMS)

## 冻结范围

沿用 [06.1 两天等臂](../v193-step061/README.md) 的 XYZ2、原始窗和归档源表。保留 218,547 个带护栏源、TCB 0 秒相位键、5 秒采样、对称 Hann 窗和原 395 个 FFT 频点。每天固定五个散点和 16／32／64／128 点各三个连续窗，联合全带每天 395 点、两天共 4,740 实维。对每个窗重做边缘协方差 $S C_\theta S^\mathsf{T}$ 的分解。完整 D 保留跨通道、跨频、跨日及复伪协方差，归一化统一回到原始 XYZ 频域测度。

冻结面板含 26 个十参数点的全部 325 对，其中近点 171 对、远点 154 对。64 条历史 G 和一对已披露的 06.1 G/P 分别登记。每一窗共 21,450 个主比较，十四窗共 300,300 个。另有 D 锚点、披露配对生成点和两个 60 实维开发后验抽样点，各自只与中心比较。银河、ACC–AST 和声波三个方向沿用三个差分步长，方向得分和曲率按观测逐项验收。四组额外探针保持在主分母之外。未启用新的物理确认流。

## 数值结果

| 每日频点 | 实维 | 窗数 | D 参考点对最大误差 | 全秩 Hann 点对最大误差 | 半径 128 远点最大误差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 60 | 1 | 1.658e-10 | 1.664e-10 | 8.986e-10 |
| 16 | 192 | 3 | 3.745e-14 | 7.926e-12 | 7.217e-12 |
| 32 | 384 | 3 | 7.322e-14 | 2.240e-11 | 3.246e-11 |
| 64 | 768 | 3 | 3.122e-13 | 1.905e-10 | 3.227e-10 |
| 128 | 1,536 | 3 | 2.719e-13 | 2.661e-09 | 8.716e-09 |
| 395 | 4,740 | 1 | 2.162e-06 | 2.185e-06 | 0.1223 |

单位均为 nat，包含参考误差。分组 RMSE、近点、方向得分、曲率、二次型和对数行列式见独立收据。

稠密 D 采用对角均衡化后的 Cholesky，并用带主元 LU 和中心白化的参数比复核。二次型及对数行列式分别归档。零修正恒等式通过同一共享接口检查。按原标准，独立参考参数对误差上限为 0.01 nat，候选点对 RMSE 上限为 $\min(0.5,0.5E_0)$，近、远点最坏差各为 0.1 nat，方向得分最坏差为 0.05 nat/$u$，点态缩放曲率为 0.01。$E_0$ 由同窗、同观测的 A-matched 参数对误差复算。方向和曲率按原差分规则计入参考误差。对角均衡化和固定 Hann 预白化的数值诊断详见独立收据。

**跨日半径 128。** 旧版远点最大差为 0.122310501 nat，重建为 0.122308696 nat。最大误差定位在零基参数点 21 → 25、历史 G 第 30 行。分解得到二次型贡献 -0.111754893 nat，对数行列式贡献 -0.010553822 nat。纳入参考误差后，历史组远点最大差 0.122309215 nat，缩放曲率最大差 0.0113075，均超过原门槛。历史组点对 RMSE 为 0.00886408 nat。新披露 G 和 P 的远点最大差为 0.0104211 和 0.0126572 nat。12 个连续子窗的频点跨度至多 127，半径掩码在其各自坐标内为恒等。五散点和联合全带会截去跨频协方差块。全带与五散点的候选白化协方差残差 Frobenius 上界的 FP64 最大估计分别为 0.064321 和 6.9981e-10。五散点的实测指标通过，但保守缩放曲率上界为 0.04979，超过 0.01，仍以完整 D 为准。端点、点对和方向上界另作独立复算。[结构误差证据](radius128-structural-bound.json)

**白化与弱方向。** 全带原始坐标下直接计算真实协方差作用时，最大白化／求解残差为 3.6e-10 和 3.48e-10。使用冻结 Hann 变换的独立全秩稠密复核覆盖三个窗、各 30 个参数点，最大内部残差为 2.32e-15，满足原 $10^{-10}$ 门槛。全秩 Hann 的零修正恒等式在 420 个窗—节点组合上差为零。原始坐标与固定 Hann 坐标的残差、二次型和对数行列式差均已归档。[独立 Hann 稠密复核](hann-dense.json)

本机协方差重建用时 354.9 秒，主面板用时 746.5 秒。全带稠密、全秩 Hann、半径 128 的因子化中位耗时分别为 0.841、7.718、0.310 秒。本机计时从已建好的协方差开始。保留 [06.0.8 A800 完整调用](../v193-step0608/README.md) 的资源判定。中心、尾部、压力层中位数 33.732、34.598、25.486 秒均超过 1 秒。

## 交接

按 v1.9.3，06.3 先用验收后的稠密 D 测各子带及联合全带的非高斯模型容量、白化累积量与含干扰参数的声波信息。逐级保留相同的物理输入、坐标及强高斯对照。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。

## 重放

从仓库根目录执行。完整物理重建需要输入收据登记的本地 TDC II 文件及带 Triangle 的 NumPy／SciPy 环境。协方差银行的矩阵可按归档哈希复核，原始矩阵只作本地中间产物。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PWD/scripts/research/route-a:$PWD/external/triangle-simulator"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT="$(mktemp -d)"
R=results/research/route-b/v193-step062
S=scripts/research/route-b
python "$S/freeze-tdcii-v193-step062.py" --verify-local --out "$OUT/input-freeze.json"
python "$S/build-tdcii-v193-step062-bank.py" --freeze-receipt "$OUT/input-freeze.json" --out "$OUT/matrices"
python "$S/run-tdcii-v193-step062.py" --freeze-receipt "$OUT/input-freeze.json" --bank "$OUT/matrices" --out "$OUT/replay"
cp "$OUT/input-freeze.json" "$OUT/matrices/covariance-bank.json" "$OUT/replay/"
python "$S/verify-tdcii-v193-step062-hann-dense.py" --freeze-receipt "$OUT/input-freeze.json" --matrices "$OUT/matrices" --out "$OUT/replay/hann-dense.json"
python "$S/certify-tdcii-v193-step062-radius128.py" --freeze-receipt "$OUT/input-freeze.json" --bank "$OUT/matrices" --out "$OUT/radius"
cp "$OUT/radius"/radius128-structural-bound.{json,npz} "$OUT/replay/"
python "$S/verify-tdcii-v193-step062.py" --root "$OUT/replay" --local-matrices "$OUT/matrices" --out "$OUT/independent-verification.json"
python "$S/verify-tdcii-v193-step062.py" --manifest --root "$R" --out "$OUT/verification-of-release.json"
~~~
