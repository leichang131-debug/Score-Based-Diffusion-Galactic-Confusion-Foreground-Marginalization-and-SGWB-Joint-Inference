# v1.9.3 · 06.1 两天等臂观测闭合

**冻结的两天等臂、XYZ2、PN0 数据闭合通过。** 14 个频带窗口完成 G/P 观测对照和四组十参数协方差对照，395 点作为 4,740 实维联合全带另行验收。该收据可交给 06.2 核验高斯求解器的误差与成本。[06.0 八项交接](../v193-step060-handoff/README.md) · [冻结协议](../../../../configs/research/route-b/v193-step061/protocol.json) · [独立验收](independent-verification.json)

## 冻结输入

使用 06.0.4 已披露的同观测 G/P，两天 5 秒采样，每天原始 17,280 点，首尾各去 33 点。对 17,214 点去均值、乘对称 Hann 窗，再做未缩放 rFFT。坐标按日期、FFT 频点、实部与负虚部、固定 XYZ2 通道变换排列。保留归档中的 218,547 个带护栏源 ID。相位以 TCB 0 秒为共同历元，源角色与官方行号进入随机键，日期和频点沿用同一个源系数。G/P 共用四个平稳成分的原始时间序列。[输入复算收据](input-freeze.json) · [坐标表](coordinates.csv)

观测重建使用 06.0.2 的延迟响应与冻结 G/P 相位。协方差对照保留 06.0.4 原来验收的 Triangle 波形渲染器。观测和协方差分别各自保留原有生成定义。四组协方差参数为 D 锚点、配对注入点和原归档第 19、25 个点。

## 频带与验收结果

每日五个散点取相对位置 0、1、197、198、394。中间四档各核验低、中、高三段。连续窗与散点以及相邻档位只比较共同频点。

| 每日频点 | 实维 | 零基起点 | G/P 最大观测相对误差 | 最大协方差相对误差 | 最大分块差值／整体范数 |
| --- | ---: | --- | ---: | ---: | ---: |
| 5 | 60 | 五散点 | 1.099e-12 | 2.207e-14 | 8.663e-15 |
| 16 | 192 | 0、190、379 | 1.826e-12 | 2.727e-13 | 1.801e-13 |
| 32 | 384 | 0、182、363 | 1.672e-12 | 1.123e-12 | 5.650e-13 |
| 64 | 768 | 0、166、331 | 1.691e-12 | 8.982e-13 | 4.515e-13 |
| 128 | 1,536 | 0、134、267 | 1.531e-12 | 7.809e-13 | 3.920e-13 |
| 395 | 4,740 | 0 | 1.348e-12 | 6.349e-13 | 3.116e-13 |

直接观测用所选频点的独立正弦／余弦和与逐源累加。平稳协方差用临时选频算子的单位行作用构造，银河部分按同一源跨两天的完整支撑累加。对照端按归档方案构造全带矩阵，再计算 $S C_\theta S^\mathsf{T}$。按日期和频带分区保存物理块差值与参照范数。对每块及其通道、实虚细分项使用完整选频协方差范数作尺度。另报告按各块自身范数归一的诊断结果。按局部范数归一时，128 个物理分块的相对差超过 $10^{-10}$，其中最大的参考块范数占完整选频矩阵范数的 2.747e-13。当前闭合结论适用于整矩阵与全局尺度下的分块残差。可比较的相邻或五点重叠窗口，最大观测和协方差误差分别为 0.000e+00 和 0.000e+00。完整协方差相对范数和全局尺度下的分块差值遵守冻结门槛 $10^{-10}$。[完整判定及分母](decision.json) · [观测与分块范数证据](closure-witness.npz)

冻结单双源跨 FFT 181 的校验通过。直接分片与联合频带、显式采样 FFT、源叠加和解析相位矩均核对。民用午夜和原始日段连接各自检查同源的相位连续性。省略其中一个源造成相对失配 0.721。交换频点、缺日、共轭、错误窗、缺源和改相位共六种输入均被拒绝。[拒绝测试和交叉块记录](decision.json) · [分块实现复跑记录](implementation-replay-note.json) · [平稳弱块独立诊断](weak-stationary.json)

## 交给 06.2

4,740 维完整 D 继续用作联立数值参考。06.0.8 的 1 秒预算失败原样保留。全带 B、全带采样与长窗生产各自需要后续收据。原 LC5.9 正式采样和 P6.6.6 长链继续暂停，独立物理确认流继续封存。

## 重放

在仓库根目录使用带 Triangle 的 NumPy／SciPy 环境。全量重放还需输入冻结清单登记的三个本地文件。具体文件身份及原始路径见冻结协议。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PWD/scripts/research/route-a:$PWD/external/triangle-simulator"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/research/route-b/verify-tdcii-v193-step060-handoff.py
python scripts/research/route-b/freeze-tdcii-v193-step061.py --out /tmp/tdcii-061-freeze.json --coordinates /tmp/tdcii-061-coordinates.csv
python scripts/research/route-b/run-tdcii-v193-step061.py --out /tmp/tdcii-061-replay
python scripts/research/route-b/verify-tdcii-v193-step061.py --root results/research/route-b/v193-step061 --local-roster
python scripts/research/route-b/audit-tdcii-v193-step061-weak-stationary.py --out /tmp/tdcii-061-weak-stationary.json
```
