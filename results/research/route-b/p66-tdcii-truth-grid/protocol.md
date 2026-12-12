# 同观测真值切片：冻结协议

本诊断独立于 P6.6.6 长链收敛。长链重试保持暂停，不调用 MCMC、nested sampling，不重新训练或选择权重。计算前已将全部坐标、观测、实际训练权重和求解器设置写入 [registry.json](registry.json)；[配置](../../../../configs/research/route-b/tdcii-p66-truth-grid.json) 与主计算脚本的 SHA-256 一同冻结。原 P6.6 验收门槛不变。

## 观测与比较对象

- 使用开发观测 `tdcii-p6-gp-development-000001` 的 G 和 P 两组，各为两天等臂时域数据。每组 FFT 形状 `(2, 395, 3)`，复数 XYZ 共 4,740 个实维度；不是 90 天生产观测。
- G 与 P 是不同的观测实现。**严格同观测**指在每一组内部，A-matched 与两个 B-linear 权重使用逐元素相等的 FFT、频率、相同参数域和 Gaussian reference。不能把 G 的 A 与 P 的 B 当成同观测比较。
- 两个实际训练种子固定为 `2605683` 和 `2605681`，对应图中的 seed 0 / seed 1；使用 receipt 的 `contract.weights`、`weight_index` 及实际权重 SHA。登记槽 `contract.run` 中默认种子的标识不覆盖实际第二种子。
- 真值直接取该观测在 `tdcii-p6-matrix.json` 中的 `fixed_registered_points[1]`，不使用历史 Figure 8 注入或后验中位数。
- 不打开 locked test。该观测已用于开发和 LC4，不能再作为独立最终测试证据。

| 参数坐标（代码） | 注入真值 | 冻结区间 |
|---|---:|---|
| `N_acc_amp` | 3.4 | [0, 20] |
| `delta_x_amp` | 7.7 | [0, 20] |
| `log_A1` | -15.19 | [-15.4, -15] |
| `alpha1` | -5.47 | [-5.7, -5.2] |
| `log_A2` | -6.11 | [-6.32, -6] |
| `alpha2` | -5.99 | [-6.2, -5.7] |
| `log_Omega_ast` | -11.65 | [-14, -9] |
| `alpha_ast` | 0.72 | [-1, 3] |
| `log_Omega_0` | -11.63 | [-13, -10] |
| `log_fp` | -2.5 | [-3, -0.5] |

图中符号、幅度单位沿用 `configs/research/shared/parameters.json`。对数参数采用原模型代码坐标；纵轴自然对数似然以 nat 计。

## 所画统计量

对每个观测固定 $x$，定义 $\ell_A(\theta)=\log p_A(x\mid\theta)$、$\ell_{B,s}(\theta)=\log p_{B,s}(x\mid\theta)$，$r_s=\ell_{B,s}-\ell_A$。图中展示

$$\Delta\ell_m(\theta)=\ell_m(\theta)-\ell_m(\theta_\star),\qquad
\Delta r_s(\theta)=r_s(\theta)-r_s(\theta_\star)=\Delta\ell_{B,s}-\Delta\ell_A.$$

减去各方法的真值点值只改变纵轴常数，不移动峰、不调平斜率，也不把真实似然值指定为训练目标。使用归一化 likelihood 的数据坐标接口，不添加先验、logit 参数变换 Jacobian 或后验权重。

一维切片固定另外九个参数为真值；二维切片固定另外八个参数为真值。这些是 **conditional likelihood**，不是 profile likelihood、边际后验或置信区间。单次随机观测的最大似然点不必恰好等于注入真值，不能以“B 比 A 更接近真值”作验收标准。

## 网格与顺序

1. 十个参数分别做局部和全参数域一维扫描。局部范围为真值左右各先验宽度的 5%，名义 41 点；宽域名义 25 点。每条曲线额外插入精确真值，并计算中心差分步长 $h$、$h/2$ 的修正项斜率和曲率。
2. 两个训练种子在相同坐标、相同观测上评价；不挑表现更好的种子。
3. 计算四组二维方向：`alpha2–alpha_ast`、`log_Omega_ast–alpha_ast`、`log_Omega_0–log_fp`、`N_acc_amp–log_Omega_ast`。每轴全参数域名义 17 点并插入精确真值。
4. 合并完全相同坐标后每个 G/P × 权重组合有 **1,868** 个坐标，其中一维及差分共 **669** 个；四套严格 B 评价总计 **7,472**。名义网格加真值会产生 42、26 或 18 个轴节点，属于预注册规则。最大值标记仅表示已保存网格最大值，不插值优化。

## 数值复核与验收

所有点主值使用 `strict_comparison`：$T=1$、`rtol=1e-11`、state/integral `atol=1e-13`。所有一维/差分点及每张二维图确定性的 5×5 加真值子网格复算 production 设置，共 **752 点/组合**；真值、各局部一维端点及二维角点复算中等严格容差与 $T=0.95$，共 **37 点/组合**。

| 检查 | 门槛 |
|---|---|
| FFT/频率、参数域、参考上下文、权重及源代码绑定 | 全部一致 |
| 坐标完整性 | 全部登记点完成；任何失败保留并报告 |
| 独立 A 与 B 内 Gaussian reference、$\ell_B=\ell_A+r$ | 绝对差 ≤ $10^{-6}$ nat |
| production 相对 strict 的所有被测点对误差 | ≤ 0.1 nat |
| 中等严格设置相对 strict 的被测点对误差 | < 0.01 nat |
| $T=0.95$ 相对 $T=1$ 的被测点对敏感性 | < 0.01 nat |

点对误差用 $\max e(\theta)-\min e(\theta)$ 计算，覆盖已测集合内任意两点。不能把 752/37 点的求解器复核说成每个二维点都双重计算。独立 verifier 不导入主扫描程序，也不重新调用似然，重建网格并检查 53 个已跟踪 `src/sgwb_diffusion` Python 文件和两个入口依赖（共 55 个文件）与冻结提交逐字节一致。

## 解释与后续边界

- 数值复核通过只说明已测区域内 ODE 误差不足以解释曲线差异，不等于物理似然已校准。
- 第二训练种子用于区分稳定结构与训练波动；两个种子一致仍可能有共同模型误差。
- G/P 各一个观测不能给出跨注入覆盖率、无偏性或总体优劣结论。
- 有限全域二维网格用于找退化方向、边界趋势和修正驱动力，不宣称精确定位连续峰；需要细化时另行登记。
- 依据本轮结果决定后续 LC 校准诊断；不自动恢复长链、不更改原正式采样通过门槛。

绘图使用 Python/Matplotlib `text.usetex=True` 与 Computer Modern；同时保存矢量 PDF 和 PNG，原始值、求解器设置、耗时、哈希和独立核验收据均保留。
