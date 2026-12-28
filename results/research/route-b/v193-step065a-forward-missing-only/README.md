# 06.5a 原 Triangle forward 缺失批次重放

[冻结协议](../../../../configs/research/route-b/v193-step065a/triangle-forward-missing-only.json)固定了原 Triangle forward 实现、批次清单、观测时标、对照中心和误差预算。两次重放分别生成 104 批、53,248 个源，各次均保留分带 00 的 26 个和分带 01 的 271 个原 SHA-256 匹配批次。其中 7 批曾缺失，此前已找回且通过原 SHA-256。范围外分带 02 的第 422 批与分带 05 的第 686、691 批沿用已登记的两套重建文件。每套组合源库覆盖 720 批、218,547 个源，其中 613 批与原始档案文件逐字节一致。

| 历史验证 | 分带 00 | 分带 01 |
|---|---:|---:|
| 保留原始批次 / 新重放批次 | 26 / 24 | 271 / 80 |
| 两次重放最大逐源相对 L2 差 | $8.871\times10^{-12}$ | $1.358\times10^{-11}$ |
| 两套整带协方差的相对 Frobenius 差 | $7.842\times10^{-14}$ | $3.157\times10^{-15}$ |
| 两次对历史 forward 的弱坐标通过数 | 112/112，各次 | 108/108，各次 |
| 弱坐标对历史 forward 最大相对差 | $7.263\times10^{-12}$ | $2.382\times10^{-12}$ |
| 完整历史系数流 SHA-256 | 两次均未匹配 | 两次均未匹配 |

两套源库都通过七个完整协方差分带的验证。独立验收分别用批次矩阵乘法和 96 行分块对称秩更新复算全矩阵。对历史 forward 归档数据，分带 00、01 的固定方向协方差作用和 60 维投影的相对误差均不超过 $7.32\times10^{-14}$。220 个弱坐标逐项使用精确二进有理数复算。两次重放和整带比较的验收口径沿用 $10^{-10}$。[独立验收汇总](band-adjudication.json) · [逐项弱坐标和源系数](bands/sources-and-exact-weak.json) · [协方差复算](bands/covariance-pair.json)

retarded 归档用于交叉诊断。按同一阈值，两次对照在分带 00 各有 112 个超限，在分带 01 各有 104 个超限。两次独立执行共用 Triangle forward 响应实现，源 ID、同一阶段的观测历元与相位约定一致。跨执行一致性与历史二阶矩可以约束重放行为。缺失原始逐源系数传到四阶端点的 $4\times10^{-11}$ 分项仍需独立上界。[原 SHA-256 拒绝记录](../v193-step065a-numerical-repair/input-rejection.json)

在四个控制中心各抽查上轮偏差最大的对角项和混合项。固定同一个白化因子比较两套源库时，八个坐标的最大相对差为 $8.216\times10^{-13}$。改变协方差白化和 Cholesky 算法后，二者合成的逐点相对差可达 $2.870\times10^{-7}$。该诊断解释这八个坐标对白化的敏感性，其数值适用范围为登记坐标。[逐项归因和复现方法](selected-cells/selected-cell-method.md)

## 四个控制中心与 52 中心准入

四组使用原 development-A 观测及同一模型和权重。每组比较 4,740 个对角项、11,231,430 个严格混合项和 6 个模型的 4 类端点。原对数似然门槛为 0.01 nat，四组的最大差均低于 $4.14\times10^{-8}$ nat。模型汇总端点 96/96 通过原逐点门槛，96/96 与历史区间相容。四组的逐坐标最大差均超过 $10^{-10}$。

| 控制中心 | 对角项最大相对差 | 混合项最大相对差 | 历史矩锚点 | 模型端点 | 完整逐点门槛 |
|---|---:|---:|---:|---:|:---:|
| [a-010](a-010/receipt.json) | $6.427\times10^{-10}$ | $3.664\times10^{-7}$ | 10/15 | 24/24 | 未通过 |
| [a-012](a-012/receipt.json) | $4.355\times10^{-10}$ | $4.486\times10^{-8}$ | 14/15 | 24/24 | 未通过 |
| [a-013](a-013/receipt.json) | $4.889\times10^{-10}$ | $5.341\times10^{-8}$ | 15/15 | 24/24 | 未通过 |
| [a-040](a-040/receipt.json) | $9.954\times10^{-10}$ | $2.221\times10^{-7}$ | 10/15 | 24/24 | 未通过 |

严格逐点验收保留原双精度稠密因子和独立分块因子。新双分量白化的条件误差另有收据。完整准入要求缺失历史源系数、协方差与白化、端点运算分别控制在 $4\times10^{-11}$、$2\times10^{-11}$、$4\times10^{-11}$。原始逐源输入的历史四阶误差上界仍未建立，四个控制中心完整逐点验收为 0/4。52 中心未获准入。各保留流继续封存，原 LC5.9 正式采样和 P6.6.6 长链继续暂停。[独立准入判定](adjudication.json) · [新白化方法](whitening/README.md)

## 复现

从仓库根目录运行 `scripts/research/route-b/replay-tdcii-v193-step065a-forward-missing.py` 冻结和两次重放，用 `verify-tdcii-v193-step065a-forward-missing-repeat.py` 核对每批源 ID 和相位系数。用 `build-tdcii-v193-step065a-triangle-forward-hybrid-bank.py` 将每次重放与原匹配批次组装，再用 `verify-tdcii-v193-step065a-historical-forward-bands.py` 独立复算。源系数和稠密矩阵留在本地，公开收据绑定摘要和冻结登记。

```sh
python scripts/research/route-b/summarize-tdcii-v193-step065a-forward-missing-only.py \
  --evidence results/research/route-b/v193-step065a-forward-missing-only
```
