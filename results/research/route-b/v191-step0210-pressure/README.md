# v1.9.1 · 02.10 独立压力层风险收据

**02.10 压力层补充验收通过，具备第 03 项独立外推的准入条件。** 第 03 项及后续确认流本轮保持封存。LC5.9 正式采样与原 P6.6.6 长链继续暂停。正式 02.9 广域和同矩混合的验收记录保持有效。[正式压力层协议](../../../../configs/research/route-b/tdcii-v191-step0210-pressure.json) · [本轮独立验收](independent-verification.json) · [裁决与分母](decision.json)

## 抽样域、设计功效与隔离

低 ACC 的范围为 0.5 至 3。高幅低斜率 AST 使用 $\log_{10}\Omega_{\rm ast}$ 的 −10.25 至 −9.1 和 AST 斜率的 −0.99 至 −0.4。第三层取两项的交叉。仅低 ACC 层的 AST 斜率、仅高幅低斜率层的 ACC 均使用原 [0.15,0.85] 分位范围，确保三个层互斥。其他轴保留相同内域分位。每层在登记物理盒中独立均匀抽样。

先登记每层 64 个开发中心、中心内 32 对 G/P 的先导，再按两级重采样从 256 和 512 两个候选中签发最小合格设计。签发设计的四类边界零假设错误通过率最大上界为 4.396%，经验和半间隔备择的联合功效最小下界为 94.712%。这两个数值适用于已登记的经验与罕见扰动模型。[先导与签发](../v191-step0210-pressure-development/README.md)

正式观测包含每层 **256 个新中心 × 32 对 G/P**，三层共 **24,576 对**，共 49,152 条观测。先冻结正式尺寸、分层、权重、代码以及各层独立中心、配对和重抽样流，再生成观测。目标仍是两天等臂 XYZ2、每天五点、60 实维及相同的十参数先验和 126,308 个响应源。每对 G/P 共享 ACC、OMS 及 SGWB，实现的源相位和 G 高斯系数各自独立。两套 B 与 D 在每个 $y$ 及同一参数点上计算。

## 验收

沿用原定义的 ACC–AST 平方得分损失差、P 和 G 的每维超额负对数似然。每个中心先平均配对实现和两个训练种子，再逐层等权。各层 16,000 次普通线性百分位整中心重采样，单侧尾概率 0.05/24，数值留量分别为 $10^{-5}$、$10^{-8}$、$10^{-8}$。三个风险非劣界沿用广域数值 0.25、0.01 和 0.01，各层各端点分别验收。逐种子上界、中心分数和杠杆诊断另存于筛选收据。

| 正式压力层 | P 组 ACC–AST 上界 | P 每维超额 NLL 上界 | G 每维超额 NLL 上界 | 子层判定 |
| --- | ---: | ---: | ---: | :---: |
| 仅低 ACC | 0.015206797 | 1.6024442e-05 | 2.1106401e-05 | 通过 |
| 仅高幅低斜率 AST | 0.014732218 | 1.0103005e-06 | 2.5316022e-06 | 通过 |
| ACC–AST 交叉 | 0.063366225 | 8.5706929e-06 | 9.0287636e-06 | 通过 |

独立复算校验了 12,288,000 个重采样索引、全部比较端点、源 ID、十参数中心及原始观测哈希。压力层与开发先导、原正式 02.9 及其他已登记队列查重。固定观测双步长审计覆盖 48 个中心，计算最大差为 4.709e-06。开发阶段首次数值复算中，小 SGWB 协方差的矩阵减法导致共享噪声直接重建出现约 1.46e−9 的最大差。正式阶段同一路径的最大差为 7.401e-11，保留为条件数敏感性诊断。独立重建逐源前景与固定协方差共享噪声后再合成，同一冻结容差下的最大观测差为 3.39e-12。正式生成与独立验收累计 547.5 秒，峰值 RSS 4.19 GiB，资源门槛为 true。[物理收据](physical-receipt.json) · [统计逐层验收](screening.json)

## 进入第 03 项的范围

本次仅核验三条登记压力盒内的风险非劣。第 03 项仍要在全新分层中心验证参数外推、方向得分和四阶误差。02.9 独立投影的六阶误差约为 D 的 4.6 倍，完整频带迁移和十参数后验独立增益仍待验证。上一次 02.10 报告保存了零分母的历史结论和开发留出结果。三个压力层的 ACC–AST 上界均为正，交叉层上界最高。本次通过支持在登记压力盒内的非劣结论。[原 02.10 审计](../v191-step0210-handoff/README.md)

## 复算

从仓库根目录运行。Triangle 环境需能读取已核验的本地 TDC II 输入和响应。以独立验证器读取公开文件，压缩观测分片按 SHA-256 原样还原。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tdcii_python=environments/triangle-gb/.venv/bin/python
tdcii_scripts=scripts/research/route-b
tdcii_evidence=results/research/route-b/v191-step0210-pressure
tdcii_scratch=$(mktemp -d)
export MPLCONFIGDIR="$tdcii_scratch/mpl"
(cd "$tdcii_evidence" && shasum -a 256 -c SHA256SUMS)
cp "$tdcii_evidence"/*.json "$tdcii_evidence"/screening-statistics.npz "$tdcii_scratch"/
"$tdcii_python" -B "$tdcii_scripts/restore-tdcii-pressure-0210.py" --parts-dir "$tdcii_evidence/physical-parts" --out "$tdcii_scratch/physical.npz"
"$tdcii_python" -B "$tdcii_scripts/verify-tdcii-pressure-0210.py" --out "$tdcii_scratch" --write-receipt "$tdcii_scratch/independent-verification.json"
"$tdcii_python" -B "$tdcii_scripts/decide-tdcii-pressure-0210.py" --out "$tdcii_scratch"
```
