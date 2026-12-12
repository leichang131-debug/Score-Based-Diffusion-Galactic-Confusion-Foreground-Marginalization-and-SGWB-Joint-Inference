# 十参数双轴对照：B-linear PF 条件切片与高斯似然边际后验

本组图用于与王赫老师的 `pf_gaussian_comparison.pdf` 形成直观对照。每页是十参数、5×2 面板，使用 Python/Matplotlib 与实际 LaTeX 排版。两类统计量放在同一个横坐标上：蓝色左轴为 **B-linear PF slice** 的条件对数似然差，橙色右轴为 **A-matched 高斯似然的边际后验概率密度**。

## 图件

- [四页合并 PDF](comparison.pdf)：G 主种子、P 主种子、G 第二种子、P 第二种子。
- 主训练种子 2605683：[G PDF](p66_G_PF_seed2605683_Amatched_marginals.pdf) / [PNG](p66_G_PF_seed2605683_Amatched_marginals.png)，[P PDF](p66_P_PF_seed2605683_Amatched_marginals.pdf) / [PNG](p66_P_PF_seed2605683_Amatched_marginals.png)。
- 第二训练种子 2605681：[G PDF](p66_G_PF_seed2605681_Amatched_marginals.pdf) / [PNG](p66_G_PF_seed2605681_Amatched_marginals.png)，[P PDF](p66_P_PF_seed2605681_Amatched_marginals.pdf) / [PNG](p66_P_PF_seed2605681_Amatched_marginals.png)。

## 两个纵轴的严格含义

左轴：

$$\Delta\log L_{B,s}(\theta_i)=\log L_{B,s}(\theta_i,\theta_{\star,-i};x)-\log L_{B,s}(\theta_\star;x).$$

其余九个参数固定在本次注入真值，直接使用此前保存的严格 ODE 网格值；减去真值点只改变零点。蓝色圆点是已评价节点，连线只连接节点；菱形是局部、全域及差分一维节点并集的最大节点，不代表连续优化所得最大值。`PF max at prior edge` 标记最大节点位于先验边界。

右轴：

$$p_A(\theta_i\mid x)=\int p_A(\boldsymbol\theta\mid x)\,d\boldsymbol\theta_{-i}.$$

使用已通过正式验收的 A-matched 十维联合 MCMC 链的经验边际直方图。每组链为 `4×24576×10`，每链按原审计去掉前 256 步，共 **97,280 个保留状态**。保留拒绝造成的重复状态，等权汇总，不抽稀，不使用提议拟合样本，不对条件切片取指数来代替边际后验。

G 来源为 `G-A-matched-weighted-em-2345-conditional/formal/checkpoint.npz`；P 来源为 `P-A-matched-slice-boost2.0/formal/checkpoint.npz`，均位于 [首对正式链归档](../../p66-tdcii-first-fit/)。文件名中的 `weighted-em` 是提议构造方法，最终 MCMC 状态仍等权。

每个面板的 A 与 B 使用**同一个观测** `tdcii-p6-gp-development-000001/G` 或 `/P`。两套网络训练种子共用同一组 A 后验，只有蓝色 B-linear 曲线随种子改变。观测为两天等臂时域，尚非 90 天三配置结果。

## 统一坐标与后验归一化

1. 每个参数的横轴取以下集合的包络：G/P 各自中央 99.9% 后验分位数、注入真值、两个训练种子在 G/P 上距各自最高值不超过 10 nat 的所有已保存 PF 节点；加 4% 宽度留白并限制在登记先验内。这也覆盖两套种子的最大节点及分离的已采样高似然区域。未评价节点之间仍可能有未解析结构。
2. **四张图中同一参数的横轴、左纵轴、右纵轴、直方图 bin 边界均相同。** 左轴使用线性 nat 标度，不为了某个种子自动放大，也不裁去已显示 PF 曲线的低似然部分。小幅近真值差异可结合[原一维局部图](../README.md)阅读。
3. 直方图先对每个参数在 G/P 全部样本的共同最小值至最大值之间划分 80 个等宽 bin。完整密度为 `bin_count / (97280 × bin_width)`，完整积分为 1，之后才应用显示范围。显示范围外的少量尾部没有被重新归一化。
4. 横轴直接使用链中的 `draws` 代码/论文坐标。`log_A1`、`log_A2`、`log_Omega_ast`、`log_Omega_0`、`log_fp` 的密度就是对应 **log10 坐标的密度**；没有变换成线性幅度密度。噪声幅度使用论文的 $N_{\rm acc}$ 与 $\delta x$，分别按 $10^{-15}\,\mathrm{m\,s^{-2}\,Hz^{-1/2}}$、$10^{-12}\,\mathrm{m\,Hz^{-1/2}}$ 缩放。

实际截去的尾部如下，每张图的面板内同时注明百分比：

| 观测 | 参数 | 显示范围外状态 | 比例 |
|---|---|---:|---:|
| G | $N_{\rm acc}$ | 1 / 97280 | 0.001028% |
| G | $\delta x$ | 3 / 97280 | 0.003084% |
| P | $\delta x$ | 6 / 97280 | 0.006168% |
| 其余 | 全部其他面板 | 0 | 0% |

因此每个面板实际至少显示 **99.9938%** 的保留样本质量，高于 99.9% 的设计下限。这里的百分比是有限 MCMC 样本中的经验质量。

## 与老师图的对应与解释

颜色、双纵轴、注入虚线、最大节点菱形沿用同类展示思路。老师提供的 PDF 明确标注 PF 与 Gaussian marginal 来自两个不同观测；本图改为严格同观测，以减少比较中由观测实现不同引入的变化。参数集合保留本项目原十参数配置。

蓝线与橙色直方图分别是条件似然和边际后验，它们的峰位不同可能同时包含参数退化、边际化及似然模型差异。两条纵轴的高度、面积或表观宽度不能直接等同。最大节点偏离真值既不是单次观测有偏的充分证明，也不是训练时应强制峰值位于真值的理由。

图例明确限定为 **B-linear PF slice**，不能将本图解释成完整非线性扩散残差模型已经通过物理校准。原 A/B 同统计量切片及二维图继续保留，用于归因。

## 可复现代码和证据

- [纯绘图脚本](../../../../../scripts/research/route-b/plot-tdcii-p66-dual-axis.py)
- [独立验证脚本](../../../../../scripts/research/route-b/verify-tdcii-p66-dual-axis.py)
- [作图数值、bin、范围、完整链证据](plot-data.json)
- [文件哈希、实际坐标范围及合并顺序](plots-manifest.json)
- [独立数值验收](verification.json)
- [逐页 PDF 渲染检查](render-review.json)

在仓库根目录、已经配置 Matplotlib/Numpy 的 Python 环境中运行：

```bash
python scripts/research/route-b/plot-tdcii-p66-dual-axis.py
python scripts/research/route-b/verify-tdcii-p66-dual-axis.py
```

需要 `latex`、`dvipng`、`pdftex` 在 PATH 中。合并 PDF 使用 `pdfinclusioncopyfonts=1` 保留每页原始字体。脚本不启动采样、不训练网络、不重新评价似然。原长链重试保持暂停。
