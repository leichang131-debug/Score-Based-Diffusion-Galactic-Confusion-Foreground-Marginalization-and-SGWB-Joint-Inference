# 06.5a 四个 Triangle forward 控制中心的条件数值凭证

[续验冻结登记](../../../../configs/research/route-b/v193-step065a/forward-coordinate-completion.json)保留 132 项既有通过，并枚举缺失的 252 项。每个中心有两套源库和两个协方差目标。六个模型各有方向、全张量、对角和严格混合四类端点，完整分母为 384。白化、算术及历史源误差分项沿用 $2\times10^{-11}$、$4\times10^{-11}$ 和 $4\times10^{-11}$ 的预算。历史总门槛为 $10^{-10}$。

每个独立全源实算使用相同的冻结参数、权重、正下界和对应系数清单。协方差使用登记的二进制矩阵或细 Gram 合成矩阵，由新高精度因子及双分量三角逆确定。对每个源和每组权重，分别投影余弦与正弦分量。用严格四相位恒等式计算全张量、对角和混合端点。混合收缩按严格上三角定义，使用全坐标和扣除对角再除以二。独立逐坐标法将相位射线变成正的坐标平方向量，并累加对称 Gram，显式计算每个对角和混合单元。两种全源算法都核对 720 批、218,547 个源和每源四相位。

解析白化证明、算术设计界和实测证明分别留档。端点归一化采用冻结的 $q_{\rm lower}$。显式逐坐标比较采用原相对门槛，以 B 重放的正坐标值为参照，另给出二进制运算和各自精确白化坐标的区间。条件数值验收针对同一源库的端点求值误差。逐坐标验收另外比较两套源库在各自精细 Gram 白化坐标中的四阶矩。

## 结果

**原缺失 252/252 项条件数值凭证通过，合并既有收据共 384/384 项通过。** 在 a-040/A 的存档协方差目标上，初始解析白化界有三个混合端点超出白化分项预算。固定源库和协方差，使用独立四相位收缩得到更紧的上界，三个端点均通过。[初始解析审计](analytic-complete-with-initial-overruns.json) · [三项复验](measured-vs-analytic/a-040-A-factor_only-audit.json)

16 套全源独立收缩中的 288/288 项实测收据通过原条件门槛。对应的独立解析设计通过 285/288 项。8 份显式逐坐标矩阵对模型的对角与混合收缩均与独立全源结果在各自误差预算内闭合，共 96/96 项。[最终验收](adjudication.json) · [384 项独立审计](independent-audit.json)

每个中心比较 4,740 个对角项和 11,231,430 个严格混合项。点差超门槛按 A/B 精细 Gram 白化后逐坐标比较，区间栏同时计入两边的算术和白化误差。

| 中心 | 项 | 点差超门槛 | 区间证明通过 | 区间证明超限 | 区间未决 |
| --- | --- | ---: | ---: | ---: | ---: |
| [`a-010`](sheets/a-010/exact-chart-comparison.json) | 对角 | 0 | 3,163 | 0 | 1,577 |
| [`a-010`](sheets/a-010/exact-chart-comparison.json) | 混合 | 149,846 | 79,206 | 0 | 11,152,224 |
| [`a-012`](sheets/a-012/exact-chart-comparison.json) | 对角 | 0 | 3,277 | 0 | 1,463 |
| [`a-012`](sheets/a-012/exact-chart-comparison.json) | 混合 | 135,718 | 246,150 | 0 | 10,985,280 |
| [`a-013`](sheets/a-013/exact-chart-comparison.json) | 对角 | 0 | 3,353 | 0 | 1,387 |
| [`a-013`](sheets/a-013/exact-chart-comparison.json) | 混合 | 137,668 | 253,791 | 0 | 10,977,639 |
| [`a-040`](sheets/a-040/exact-chart-comparison.json) | 对角 | 0 | 3,197 | 0 | 1,543 |
| [`a-040`](sheets/a-040/exact-chart-comparison.json) | 混合 | 145,240 | 119,000 | 0 | 11,112,430 |

全坐标两套重建的比较，共覆盖 18,960 个对角和 44,925,720 个严格混合单元对。留档各中心点差最大值和位置、区间判定以及矩阵校验值。区间未决的坐标保留为未决。[历史对照的原逐点门槛](../v193-step065a-forward-missing-only/adjudication.json)仍为 0/4。

## 历史源误差和准入

107 个历史批次仍缺失。其中 104 批位于分带 00、01，另外三批位于分带 02、05。存档中心资料可复算四阶汇总或诊断与历史区间的相容性。历史逐源系数与历史白化、算术误差证据缺失，源分项的 $4\times10^{-11}$ 上限未获独立认证。原 SHA-256 拒绝、四中心历史控制结果和暂停状态保留。52 个中心未启动，各保留流继续封存，原 LC5.9 正式采样和 P6.6.6 长链继续暂停。

高阶数据采用四个已登记中心的 4,740 维等臂两天表示。新矩阵比对只使用精细 Gram 协方差目标的两次独立重放的源库，所有 16 个协方差目标的物理端点收缩均保持原配额。

对全部 384 项实测端点独立复算历史相容性。96 个方向端点中，96 项仍需历史参考的额外误差半径。历史对角和混合区间的宽度无法约束该分项。本次没有独立证明该上限，也没有证明实际源误差超限。[历史源误差方法及边界](source/historical-source-budget-method.md) · [独立历史源审计](source/historical-source-budget-audit.json) · [历史点与二阶约束诊断](source/historical-source-linear-null.json) · [384 项历史实测复算](source/historical-source-measured-panel.json)

## 复现

从仓库根目录启用同一科学计算环境，使用 [原 Triangle forward 重放及各源库的复现配置](../v193-step065a-forward-missing-only/reproduction.md)。源系数和稠密矩阵保存在本地，仓库收据绑定这些文件的 SHA-256。

```sh
python scripts/research/route-b/summarize-tdcii-v193-step065a-forward-coordinate-completion.py \
  --evidence results/research/route-b/v193-step065a-forward-coordinate-completion --final
```
