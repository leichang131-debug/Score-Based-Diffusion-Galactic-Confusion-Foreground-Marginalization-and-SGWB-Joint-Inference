# v1.9.3 · 06.3 非高斯容量与声波信息

**06.3 独立验收通过。06.4 可进入两天等臂的归一化扩容开发。** 联合全带的物理四阶统计超过旧 B/E 的容量。干扰参数自由度明显降低声波信息。

[冻结协议](../../../../configs/research/route-b/v193-step063/protocol.json) · [独立验收](independent-verification.json) · [逐中心和频窗摘要](windows.csv) · [文件校验](SHA256SUMS)

## 冻结输入与数值桥接

沿用 06.2 验收的两天等臂 XYZ2、5 秒采样、对称 Hann 窗、218,547 个源与 TCB 0 秒历元。五个独立开发中心覆盖带内峰频、低 ACC 与低峰频、高幅低斜率 AST 与高峰频的组合、低 ACC 和高幅低斜率 AST 交叉区，以及高 ACC 与低 AST 的组合。每层冻结一次随机抽样。历史注入点单列。每日五散点，16／32／64／128 连续点的低中高窗口，以及每日 395 点联合全带，共 14 个窗口和 84 个中心—窗口组合。

每窗的 $S C_\theta S^\mathsf{T}$ 保留跨日、跨频、跨通道关联和复伪协方差。独立比较原坐标均衡化 Cholesky、带主元 LU 及固定 Hann 中的稠密 Cholesky。重建历史全带协方差相对 06.2 第 26 号矩阵的 Frobenius 差为 $1.25\times10^{-15}$，该点 14 窗与归档密度最大差 $1.93\times10^{-8}$ nat。[数值桥接](dense-bridge.json) · [相干源银行](source-bank.json)

## 白化四阶累积量与容量

用完整 D 的 Cholesky 因子白化逐源正弦、余弦响应。独立均匀初相位的四阶张量可准确写成
\[
 K=-\tfrac14\sum_{s}\sum_{p=0}^3 v_{sp}^{\otimes4},
 \qquad v_{sp}=L_\theta^{-1}\bigl(a_s\cos(p\pi/4)+b_s\sin(p\pi/4)\bigr).
\]
每窗复算完整坐标的负双迹 $H_P=-\sum_{i,j}K_{iijj}$、源能量平方和、Cauchy 下界、24 条独立探针、8 维正交子空间完整张量，以及基于最强相位原子的完整张量 Frobenius 上下界。60 实维另验 60 个对角和 1,770 个混合项。4,740 维张量以全部逐源四重外积和隐式表示，归档精确收缩及范数上下界。全带强相位原子的辅助检查中，原坐标稀疏逆块算法与直接白化有最高 $4.38\times10^{-10}$ 的相对差。最终使用直接白化的原子质量和 Gram 构造范数界，原冻结张量精度门槛保持 $10^{-10}$。 [数值处理记录](tensor-chart-note.json)

单方向 B 和显式 E 在 $\lambda=0.50$、$\delta<0.97$ 时均满足 $H<0.88529281$。同组可同时激活 $r$ 条正交方向时，上限为 $0.88529281r$。由 $H_P$ 推得的必要方向数只约束双迹容量。整个张量、组内正交及参数依赖在 06.4、06.5 再验。冻结的两个 60 实维 B 权重另作五散点比较。[张量收据](tensor-receipt.json) · [双种子投影](projected-B-capacity.json)

| 每日频点 | 每中心窗数 | 五个新中心的 $H_P$ 范围 | 新中心中超出 B/E 容量的窗数 |
| ---: | ---: | ---: | ---: |
| 5 | 1 | 0.035761–0.55689 | 0/5 |
| 16 | 3 | 0.017375–3.822 | 4/15 |
| 32 | 3 | 0.16304–11.322 | 8/15 |
| 64 | 3 | 0.25189–20.694 | 9/15 |
| 128 | 3 | 0.49618–51.075 | 12/15 |
| 395 | 1 | 9.1455–108.1 | 5/5 |

六个中心的 84 个组合中，有 51 个的实测双迹超过旧 B/E 容量，因而排除其完整张量匹配。联合全带有 6/6 个仅凭全源表的 Cauchy 下界也能排除旧结构。历史全带 $H_P=66.21214$，所需最少方向数 75。其完整张量范数界约为 [2.67987, 40.58151]。60 实维另用对称矩阵 Gram 对完整张量的 Frobenius 范数做独立精确复算。范数界由解析不等式在 FP64 下求值。[60 维完整张量范数](scatter-tensor-norm.json)

## 声波信息与条件数

去声波将声波谱设为零。移峰保持峰振幅并将峰频移至 20.732 mHz。固定干扰参数的 KL 采用 $D_{\mathrm{KL}}(G_\mathrm{inj}\Vert G_\mathrm{alt})$。另归档单次对数似然比标准差。考虑干扰参数时，将声波两项先验宽度归一化协方差导数投影到八个干扰导数的正交补，记录局部有效 Fisher 和截断敏感性。若 $R_s$、$R_\eta$ 为协方差导数经白化与 Frobenius 打包后的声波、干扰列，则 $F_{s\mid\eta}=R_s^\mathsf{T}(I-U_\eta U_\eta^\mathsf{T})R_s$，其中 $U_\eta$ 由干扰列的 SVD 得出。有限变化另构造四个幅度参数的先验盒内可行替代，用其精确 KL 给出优化后有限 KL 的上界。标准差按高斯 D 计算，逐源 P 的四阶项可能改变实际波动。[声波计算](sound-information.json)

| 联合全带中心 | $H_P$ | 必需方向数 | 去声波固定 KL／可行上界 (nat) | 移峰固定 KL／可行上界 (nat) | 有效 Fisher 保留比例 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 历史锚点 | 66.2121 | 75 | 3.9036 / 0.055221 | 3.4456 / 0.06452 | 0.917% |
| 带内峰频内部 | 9.8226 | 12 | 0.039531 / 0.0025104 | 0.0341 / 0.0025646 | 2.292% |
| 低 ACC 与低峰频 | 108.1000 | 123 | 4.3074 / 0.081157 | 3.2023 / 0.042699 | 1.086% |
| 高幅低斜率 AST 与高峰频 | 9.1455 | 11 | 0.022886 / 0.0076888 | 0.0057061 / 0.0018421 | 7.813% |
| 低 ACC、强 AST 交叉 | 21.9839 | 25 | 9.5278 / 0.14638 | 8.2304 / 0.17251 | 2.734% |
| 高 ACC 与低 AST | 12.6436 | 15 | 5.6412 / 0.18345 | 4.9318 / 0.18688 | 1.501% |

历史联合全带原坐标条件数为 1.47e+13，对角均衡后为 5.15e+08。84 个组合用逆算子 Lanczos 独立复核，原坐标和均衡坐标的最大相对差分别为 0.000415 和 2.51e-08。原坐标条件数取决于尺度，保留两种坐标供后续算法选型。[条件数复核](conditions.json)

v1.9.3 第 06.3 节旧表的每日 128 点中段，移峰 KL 复算为 1.99943951 nat。旧表列出的 2.064 是单次对数似然比标准差 2.06373708 nat 的四舍五入值。两个数值分别列入本批验收。

## 06.4 交接

沿用完整 D，先验证带条件补空间的投影对照，再检验组内正交且多方向可同时激活的归一化候选。保留旧式完整 E 的容量结果，单列新 $\mathrm E_{\rm group}$。4,740 实维完整 D 的资源判定仍以 06.0.8 的完整调用计时为准。06.3 原表的约 $1.12\times10^9$ 使用均衡坐标无穷范数估计，本批分别给出原坐标与对角均衡坐标的谱条件数。原 LC5.9 正式采样和 P6.6.6 长链继续暂停，独立物理确认流继续封存。

## 复现

从仓库根目录使用带 Triangle、NumPy、SciPy 的物理环境。物理重放需要冻结收据登记的本地 TDC II 文件。协方差与逐源中间结果写入临时目录。公开验收可直接复算归档数值和 SHA-256。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PWD/scripts/research/route-a:$PWD/external/triangle-simulator"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT="$(mktemp -d)"
R=results/research/route-b/v193-step063
S=scripts/research/route-b
python "$S/freeze-tdcii-v193-step063.py" --verify-local --out "$OUT/input-freeze.json"
python "$S/build-tdcii-v193-step063-source-bank.py" --out "$OUT/sources"
python "$S/build-tdcii-v193-step063-bank.py" --freeze-receipt "$OUT/input-freeze.json" --source-bank "$OUT/sources" --out "$OUT/matrices"
python "$S/run-tdcii-v193-step063-tensor.py" --source-bank "$OUT/sources" --dense-bank "$OUT/matrices" --out "$OUT/tensor"
python "$S/measure-tdcii-v193-step063-information.py" --freeze "$OUT/input-freeze.json" --foreground "$OUT/sources" --matrices "$OUT/matrices" --out "$OUT/info" --cache "$OUT/cache"
python "$S/replay-tdcii-v193-step063-scatter-tensor.py" --source "$OUT/sources" --dense "$OUT/matrices" --out "$OUT/scatter-tensor-norm.json"
python "$S/verify-tdcii-v193-step063-conditions.py" --bank "$OUT/matrices" --out "$OUT/conditions.json"
python "$S/evaluate-tdcii-v193-step063-capacity.py" --freeze-receipt "$OUT/input-freeze.json" --out "$OUT/projected-B-capacity.json"
mkdir "$OUT/replay"
cp "$OUT/input-freeze.json" "$OUT/projected-B-capacity.json" "$OUT/scatter-tensor-norm.json" "$OUT/conditions.json" "$OUT/replay/"
cp "$OUT/sources/source-bank.json" "$OUT/matrices"/{covariance-bank,dense-bridge}.json "$OUT/matrices/dense-bridge-witness.npz" "$OUT/replay/"
cp "$OUT/tensor"/{tensor-receipt.json,tensor-witness.npz} "$OUT/info"/sound-information.{json,npz} "$OUT/replay/"
python "$S/verify-tdcii-v193-step063.py" --root "$OUT/replay" --source-bank "$OUT/sources" --dense-bank "$OUT/matrices" --out "$OUT/replayed-panel.json"
python "$S/verify-tdcii-v193-step063.py" --manifest --root "$R" --out "$OUT/verification-of-release.json"
~~~
