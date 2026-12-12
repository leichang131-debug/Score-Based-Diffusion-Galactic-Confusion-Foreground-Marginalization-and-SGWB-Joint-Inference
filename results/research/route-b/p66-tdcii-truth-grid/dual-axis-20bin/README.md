# 十参数双轴图：20-bin 展示版本

本版本增加 20-bin 后验直方图，便于与王赫老师的十参数比较图对照。沿用同观测的 B-linear PF 条件似然与 A-matched 边际后验；[80-bin 原图及完整说明](../dual-axis/README.md)继续保留。

## 阅读入口

- [四页合并 PDF](comparison.pdf)：G 主训练种子、P 主训练种子、G 第二训练种子、P 第二训练种子。
- 种子 2605683：[G PDF](p66_G_PF_seed2605683_Amatched_marginals_20bin.pdf) / [PNG](p66_G_PF_seed2605683_Amatched_marginals_20bin.png)，[P PDF](p66_P_PF_seed2605683_Amatched_marginals_20bin.pdf) / [PNG](p66_P_PF_seed2605683_Amatched_marginals_20bin.png)。
- 种子 2605681：[G PDF](p66_G_PF_seed2605681_Amatched_marginals_20bin.pdf) / [PNG](p66_G_PF_seed2605681_Amatched_marginals_20bin.png)，[P PDF](p66_P_PF_seed2605681_Amatched_marginals_20bin.pdf) / [PNG](p66_P_PF_seed2605681_Amatched_marginals_20bin.png)。

## 展示约定

1. 每四个相邻的原 80-bin 合并为一个，得到 20 个等宽 bin；同时从完整保留链重新计数并核对两种计算完全一致。
2. 每组使用原验收后的 97,280 个状态，按 `count / (97280 × bin_width)` 归一化。拒绝产生的重复状态仍保留，不截样本后重新归一化，不做高斯拟合或 KDE 平滑。
3. 四张图中每个参数的横轴、左右纵轴范围相同，且与原 80-bin 图完全一致。蓝色 PF 数值、注入位置和最大网格节点全部不变。
4. 对数参数仍在原 log10 坐标下绘制密度；保留 Python/Matplotlib、实际 LaTeX 字体及论文符号。
5. 图例写明 `B-linear PF slice` 和 `A-matched posterior marginal (Gaussian likelihood)`。Gaussian 描述数据似然，参数后验不必是高斯或单峰。20-bin 只改变直方图分辨率，不构成对物理多峰的判定。

数据仍为 `tdcii-p6-gp-development-000001` 的两天等臂时域 G/P 观测。每个面板内部的 A/B 使用同一观测；两个训练种子使用相同的 A-matched 后验样本。

显示范围外的样本与 80-bin 版本一致：G 的加速度幅度 1 个、G/P 的光学幅度分别 3/6 个，其余参数 0 个；最多省略约 0.006168%。按完整样本归一化后才应用显示范围，图中注明实际尾部比例。蓝色条件似然与橙色边际密度的纵轴高度不能直接比较。

## 复现与核验

```bash
python scripts/research/route-b/plot-tdcii-p66-dual-axis-20bin.py
python scripts/research/route-b/verify-tdcii-p66-dual-axis-20bin.py
```

在仓库根目录使用配置好的 Numpy/Matplotlib 环境，PATH 中需要 `latex`、`dvipng` 和 `pdftex`。本次没有启动采样、训练或新似然计算。

- [绘图脚本](../../../../../scripts/research/route-b/plot-tdcii-p66-dual-axis-20bin.py)
- [独立验证脚本](../../../../../scripts/research/route-b/verify-tdcii-p66-dual-axis-20bin.py)
- [作图数值与原 80-bin 输入绑定](plot-data.json)
- [图件哈希与实际坐标范围](plots-manifest.json)
- [独立验收收据](verification.json)
- [逐页 PDF 渲染检查](render-review.json)
