# 02.5 显式非高斯对照 E 验收

**通过。可以进入 02.6 的方向与振幅开发比较。** 完整 E 已在两天等臂、每日五点、60 个实坐标上验证。三个压缩模型已完成独立数值比较。同一冻结物理域内的工程结果可以用于后续开发。第 03 项尚未准入。LC5.9 正式采样和原 P6.6.6 长链继续暂停。

[预登记配置](../../../../configs/research/route-b/tdcii-v191-step025.json) · [原始收据](verification.json) · [逐中心面板](panel.npz) · [独立核验](independent-checks.txt) · [重放记录](replay.json)

## 观测与显式密度

[预登记 dd121d8](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/dd121d8ed44be8c2d3bbcd0a2d84f372c561f408) 在运行前锁定 02.4 的八个中心、分析坐标、用于压缩排名的另一个锚点及开发流 2612692501。每中心生成两对 G/P，配对保留相同的标准高斯随机量。生成 P 时用独立初相位逐源求和，并用相同的有限窗协方差拆出高斯余项。32 条观测均固定在原始坐标中，参数扰动只改变模型。02.3 的裁决和已封存的验证流保持原记录。

在每个参数中心，定义 $\delta=(H/2\lambda)^{1/4}$，固定 $\lambda=0.50$。将同一恒星的四对正负等价方向合并，得到 $w_i=\|c_i\|^4/4$、$H=\sum_i w_i$ 和 $u_i=c_i/\|c_i\|$。密度为

$$
p_E(y\mid\theta)
=\frac{\varphi_{60}(z)}{|\det L|}
\left[(1-\lambda)+\lambda\sum_i\frac{w_i}{H}
\frac{b_\delta(u_i^{\mathsf T}z)}{\varphi_1(u_i^{\mathsf T}z)}\right],
\qquad z=V^{\mathsf T}L^{-1}y .
$$

$b_\delta$ 为均值 $\pm\delta$、共同方差 $1-\delta^2$ 的等权双高斯。各分量沿 $u_i$ 具有零均值和单位方差，与标准高斯正交补独立。$H=0$ 时使用 $D$，$\delta\ge0.97$ 时运行器拒绝评价。对 126,308 个源，实际共有 1,010,464 个未合并相位项和 505,232 个合并项。八个中心的 $\delta$ 介于 0.23306 和 0.66865。

在固定对角缩放的原始坐标中，设 $Q=C^{-1}$，$r$ 为未乘参数振幅 $\alpha$ 的固定源相位响应，$p=r^{\mathsf T}Qr$，$b=r^{\mathsf T}Qy$。此时

$$
t=b/\sqrt{p},\quad w=\alpha^4p^2/4,\quad
\dot Q=-Q\dot C Q,\quad
\dot t=\frac{r^{\mathsf T}\dot Q y}{\sqrt p}-\frac{t\,r^{\mathsf T}\dot Qr}{2p},\quad
\dot{\log w}=4\dot{\log\alpha}+2\frac{r^{\mathsf T}\dot Qr}{p}.
$$

解析梯度用混合责任度累积 $\dot{\log w}-\dot{\log H}$ 及 $b_\delta/\varphi_1$ 的 $t,\delta$ 导数，其中 $\dot\delta=(\delta/4)\dot{\log H}$。稠密高斯梯度保留 $-\tfrac12\operatorname{tr}(Q\dot C)$，对数密度包含固定单位缩放和参数相关因子的完整 Jacobian。

## 先验收归一化和矩

512 点 Gauss–Hermite 积分核对一维密度比的质量和矩。由旋转分解将一维检查提升到 60 维。完整四阶张量的物理参考使用独立初相位的解析余弦和正弦矩，E 则使用逐源四节点求积。对称轴对基底给非对角项乘 $\sqrt 2$，在三个频率支撑块中精确保存张量范数和省略贡献。跨块内积通过白化矩阵核对，四阶误差包括全部张量元素。固定 DCT 切片、24 条预设方向和两个锚点强源的 8 条动态轴另行逐项比较。计算未构造全源 Gram 矩阵。

| 检查 | 最大误差 | 上限 |
| --- | ---: | ---: |
| 模型权重和及积分归一化 | $6.66\times10^{-16}$ | $10^{-12}$ |
| 均值 | $5.95\times10^{-17}$ | $10^{-7}$ |
| 协方差 | $1.15\times10^{-14}$ | $10^{-7}$ |
| 一维四阶原点矩 | $3.91\times10^{-14}$ | $10^{-12}$ |
| DCT 基的 $K_{iijj}$ | $1.30\times10^{-18}$ | $10^{-12}$ |
| 32 条四阶投影 | $2.43\times10^{-17}$ | $10^{-12}$ |
| 完整四阶张量 Frobenius 差 | $2.83\times10^{-16}$ | $10^{-12}$ |
| 密度字典与张量缓存的 $H$ 差 | $1.10\times10^{-15}$ | $10^{-12}$ |

逐源相位回放误差为 $2.97\times10^{-12}$，分带协方差误差为 $2.56\times10^{-14}$，均低于 $10^{-10}$。完整 E 匹配四阶张量。其高阶分布特性及相对于物理 P 的密度精度仍需要专门评估。

## 固定观测导数

| 诊断面板 | 最大误差 | 限额 |
| --- | ---: | ---: |
| LC1 同观测参数对差值，四／八相位 | 0 nat（存储精度） | 0.1 nat |
| LC1 改变分块布局 | 0 nat（存储精度） | 0.01 nat |
| LC2 已知多元高斯混合密度／得分 | $1.55\times10^{-15}$ nat／$4.90\times10^{-11}$ nat/$u$ | 各 $10^{-7}$ |
| LC2 零修正高斯密度／得分 | $2.22\times10^{-15}$ nat／$4.29\times10^{-11}$ nat/$u$ | 各 $10^{-7}$ |
| LC3 三方向 $h=1/128$ 与半步差 | $4.41\times10^{-3}$ nat/$u$ | 0.05 nat/$u$ |
| LC3 三方向解析与半步差 | $1.47\times10^{-3}$ nat/$u$ | 0.05 nat/$u$ |
| 13 个方向解析与 $h=5\times10^{-5}$ 差分 | $2.98\times10^{-6}$ nat/$u$ | 0.001 nat/$u$ |

常规差分与半步使用同一原始 $y$。执行器重算参数对应的协方差、源振幅和轴。LC1 采用解析端点的合并和分块复算。E 不需要概率流 ODE 或终端近似。LC2 的非零已知答案使用独立 SciPy 多元正态混合。超出 $\delta$ 上限的合成用例被拒绝。LC3 数值检查沿用已登记方向和误差预算，适用于这次新开发面板。

## 固定源集合的分块压缩

按独立锚点 `pilot.npz` 第 0 行的逐源白化功率排名。取最强的 1%、5%、10% 源，对每个保留源使用全部四个合并相位。被选集合在参数域内固定。压缩版保持完整 $C_\theta$，用保留源质量 $H_R$ 重新计算 $\delta_R$ 和混合权重。压缩版 $T_R$ 等于保留项的四阶张量。省略项 $T_O=T_P-T_R$ 的范数直接由分块缓存计算，$\Delta_T=\|T_O\|_F^2-\|T_P\|_F^2$。

| 保留源 | 最大相对四阶张量误差 | $\Delta_T$ 八中心范围 | 最大绝对对数密度差（nat） | 参数对最大误差（nat） | 最大得分差（nat/$u$） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,264（1%） | 1.2071% | $[-4.136\times10^{-3}, -1.022\times10^{-6}]$ | $4.14\times10^{-4}$ | $3.06\times10^{-5}$ | $4.45\times10^{-3}$ |
| 6,316（5%） | 0.1568% | $[-4.136\times10^{-3}, -1.022\times10^{-6}]$ | $5.37\times10^{-5}$ | $3.97\times10^{-6}$ | $5.76\times10^{-4}$ |
| 12,631（10%） | 0.0173% | $[-4.136\times10^{-3}, -1.022\times10^{-6}]$ | $4.39\times10^{-6}$ | $4.03\times10^{-7}$ | $5.82\times10^{-5}$ |

全部通过登记的工程筛选，分别要求最大相对张量误差 $\le5\%$、参数对误差 $\le0.1$ nat、最大得分差 $\le0.05$ nat/$u$。逐方向均值偏差、RMSE 及压缩模型自身的差分误差见收据。上述差异以完整 E 为参照。压缩后会改变六阶及更高阶量。后续的轴和振幅比较仍须检查第 46 节的尾部要求。

## 调用成本与交接

在单线程 CPU 上，同一观测和参数面板测量单次密度及三方向得分。每方法 24 次。变参数列含协方差构造和字典准备；固定参数列复用已准备字典。单位为毫秒。

| 方法 | 变参数 p50 / p95 | 固定参数 p50 / p95 |
| --- | ---: | ---: |
| D | 27.30 / 27.87 | 0.0150 / 0.0156 |
| 完整 E | 314.95 / 323.60 | 19.78 / 21.33 |
| 保留 1% | 30.50 / 32.07 | 0.323 / 0.347 |
| 保留 5% | 42.36 / 44.02 | 1.082 / 1.118 |
| 保留 10% | 57.00 / 57.88 | 2.117 / 2.178 |

首轮总墙钟 96.77 s，峰值 RSS 3.35 GiB。源响应重建 22.06 s，张量缓存构建 2.63 s。变参数情况下，1% 压缩版在该机器和面板上比完整 E 的中位单次调用快约 10.3 倍。与 D 相比仍有额外代价。可在 02.6 以完整 E 和固定 1% 版分别作物理四阶参考与低成本对照，保留 5% 和 10% 的误差与成本作为备选。大频带、外推和后验增益暂未覆盖。

## 重放

从仓库根目录执行。归档验证使用项目 Python 环境及 Git 中的固定数值输入。完整重放另需本机的 Triangle、TDC II 目录、原轨道和缓存。

~~~sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/triangle-gb/.venv/bin/python
base=results/research/route-b/v191-step025
(cd "$base" && shasum -a 256 -c SHA256SUMS)
"$py" -B scripts/research/route-b/verify-tdcii-v191-step025.py --verify-dir "$base"
scratch=$(mktemp -d)
export MPLCONFIGDIR="$scratch/mpl"
"$py" -B scripts/research/route-b/run-tdcii-v191-step025.py --out "$scratch/replayed"
"$py" -B scripts/research/route-b/verify-tdcii-v191-step025.py --verify-dir "$scratch/replayed"
"$py" -B scripts/research/route-b/compare-tdcii-v191-step025.py \
  "$base" "$scratch/replayed" --receipt "$scratch/comparison.json"
~~~

`panel.npz` 保存中心、方向、观测、五个模型的密度和解析得分、各步长差分、分块结果、张量收缩、稳定排名索引和逐调用计时。`stencil_valid` 标记登记的差分面板。数组中未用的两个粗步长只保留占位值。报告基线为冻结的 02.4 成果及本次预登记协议。第二次从源表重放后，完整面板对数密度和解析导数的最大绝对差分别为 $4.55\times10^{-13}$ nat 和 $2.13\times10^{-12}$ nat/$u$。
