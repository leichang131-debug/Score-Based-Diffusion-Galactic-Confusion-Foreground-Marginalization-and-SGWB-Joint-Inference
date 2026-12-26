# v1.9.3 · 06.0.3 无矩阵平稳协方差与伴随

**通过两天等臂工程验收，具备 06.0.4 固定窗预白化与密度守恒的准入条件。** 物理主对照是 TDC II PN0、XYZ2 的 34,560 个连续原始采样点。沿用每天 395 频点、4,740 实维全带及五频点、60 实维投影。真实生产域、完整不等臂响应和 90 天性能须由后续阶段验收。原 LC5.9 正式采样和 P6.6.6 长链继续暂停，独立物理确认流继续封存。

[冻结协议](../../../../configs/research/route-b/v193-step0603/protocol.json) · [06.0.2 交接](../v193-step0602/decision.json) · [准入收据](decision.json) · [归档指纹](SHA256SUMS)

## 坐标、频谱与响应

以实线性算子 $A$ 依次做日窗裁剪、去均值、对称 Hann、无缩放 rFFT 和选频，并按日、频点、$\operatorname{Re}(U X),-\operatorname{Im}(U X)$ 打包。伴随逆序转置，内部 rFFT 点对应 irFFT 的 $n_{\mathrm{FFT}}/2$，实端点单独使用 $n_{\mathrm{FFT}}$ 并省去恒零虚部。裁剪重叠时将伴随贡献相加。

整段使用正交归一 FFT。内部频点的列协方差乘子为仓库左共轭单边 CSD 的共轭除以 $2\Delta t$。物理直流与 Nyquist 系数为零，奇偶长度和非零实端点另做已知答案。`645.4875` 是既有局部平谱近似的 FFT 因子，有限窗算子直接输出原始 FFT 坐标。ACC、OMS、AST 与声波分量各计一次，银河前景使用 06.0.2 的相干分带作用。

非周期试验使用有符号滞后的块 Toeplitz 嵌入、零填充和回切。另对实际不等臂 PN2 文本轨道做跨午夜六链路 OMS 试验，使用随时间变化的延迟、Doppler 因子及其转置。其六链路 OMS 替换对应的中点 OMS 分量。中点平稳矩阵只作预条件对照，残差用非周期时变算子复测。

## 验收结果

| 核查 | 结果 |
|---|---|
| 小矩阵与端点 | 5 个白谱、复互谱及有限 Toeplitz 对照逐列重建。最大 Frobenius 相对误差 $1.31\times10^{-15}$。反转复互谱共轭及错误周期绕回均被检出。 |
| 频率依赖的四个物理分量 | 构建 17,281 个全局频点的谱表。分量投影与既有 LC2 的 60 维矩阵最大偏差 $2.50\times10^{-15}$。每个分量独立构建全带稠密参考，33 个探针的最大验收误差 $4.50\times10^{-12}$。 |
| 4,740 维合计平稳项 | 与稠密参考的最大探针误差 $8.71\times10^{-14}$。归一化伴随与双线性对称残差分别为 $1.35\times10^{-17}$、$1.45\times10^{-13}$。同观测加入相干银河项后，三份共用探针的完整 D 作用最大误差 $8.65\times10^{-14}$。 |
| 正定性 | 4,740 维合计平稳项经对角缩放 Cholesky 成功，最小主元 0.41023。两套 60 维完整 D 均成功分解，含 ACC 与 OMS 同为零的角点，最小主元分别为 0.73813 和 0.42089。未加对角扰动。 |
| 不等臂 OMS 跨午夜 | 独立时变响应与 Triangle 的相对差 $9.06\times10^{-16}$，协方差全矩阵相对差 $2.71\times10^{-12}$。中点近似回代真实算子的最大相对残差为 $3.66\times10^{-3}$。 |
| 工程时延 | 本机预建谱表的平稳矩阵作用中位数约 3.31 ms。计时覆盖伴随、整段 FFT 乘法和正向窗口。该计时独立于谱表构造、前景、求解、行列式及采样。 |

原门槛为 $10^{-10}$。合计平稳项的低频共模近零探针局部相对误差最大为 $1.83\times10^{-10}$。协议对近零探针以同量纲全局算子范数归一，局部与全局误差均保存在报告中。归档包含所用参数、频点和谱表、稠密参考探针、端点对照及正定性证据。

## 复算

在仓库根目录使用项目 NumPy、SciPy 与 Triangle 环境。完整重建写入新的目录。归档发布核验无需重新计算 4,740 维稠密矩阵。

```sh
export PYTHONPATH=src:external/triangle-simulator:scripts/research/route-a:scripts/research/route-b
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
work=$(mktemp -d)
scripts=scripts/research/route-b
python "$scripts/build-tdcii-v193-step0603-spectra.py" --out "$work/spectra"
python "$scripts/verify-tdcii-v193-step0603-reference.py" \
  --spectra "$work/spectra/spectral-tables.npz" --output "$work/reference"
python "$scripts/audit-tdcii-v193-step0603-unequal.py" --output "$work/unequal"
python "$scripts/verify-tdcii-v193-step0603-contract.py" \
  --spectra "$work/spectra/spectral-tables.npz" --output "$work/operator-contract.json"
python "$scripts/verify-tdcii-v193-step0603-release.py" --manifest
```

[谱表核查](spectral-validation.json) · [稠密与算子逐项误差](dense-reference.json) · [时变 OMS](unequal-response.json) · [接口与计时](operator-contract.json)
