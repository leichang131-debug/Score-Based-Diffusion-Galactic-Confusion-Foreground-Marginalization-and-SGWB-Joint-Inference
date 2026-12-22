# 02.8 物理风险校准 · 独立开发 B

**开发 B 已通过，正式 02.9 样本量已签发。** 锁定 512 个新广域中心，每中心 32 对 G/P，并使用 64 个新同矩混合中心，每中心 16 次。正式 02.9 队列须用专用随机流另行生成和验收。 [正式样本量收据](formal-029-sample-lock.json)

正式 02.9 和第 03 项保留流继续封存，LC5.9 正式采样和原 P6.6.6 长链继续暂停。结果限于两天等臂时域、每日五个频点、60 个实坐标。十参数先验、稠密高斯 D、两个物理模型权重与两个同矩模型权重均沿用冻结记录。 [开发 B 冻结协议](../../../../configs/research/route-b/tdcii-v191-step028-risk-development-b.json) · [最终裁决](decision.json)

## 新物理和同矩队列

物理队列 512 个新中心各 32 对 G/P，共 16,384 对。每对共享 ACC、OMS 与 SGWB 实现，逐源 P 和匹配高斯 G 各自使用注册随机流。投影包含同一 126,308 个目录源。独立验证覆盖新物理观测、冻结 D/B 密度与得分、完整四阶和历史随机流隔离，同时检查 16 个登记中心的固定观测双步长数值结果。观察到的 ACC–AST 平均风险差为 −0.000789，单对风险最大为 +5.410，全部观测均保留。新同矩队列 64 个中心各 16 次，保持已知密度的均值和协方差，使用此前冻结的两组同矩权重。 [物理收据](physical-receipt.json) · [同矩收据](mixture-receipt.json) · [独立验收](independent-verification.json)

## 四个零假设和两个备择

在新 B 队列上做 8,192 次外层模拟，每次 16,000 次共同整中心重采样。维持名义单项水平和预登记数值允许误差。四个情景各报告三族错误通过率上界，两种备择各报告联合功效下界。14 项按单侧 Clopper–Pearson、每项 \(0.05/14\) 分配蒙特卡洛误差。表中每格先列错误次数，再列上界。每项的上界要求 ≤5%。

| 零假设情景 | 原四项 | 扩展八项 | 物理风险族 |
| --- | ---: | ---: | ---: |
| 中心化边界 | 87/8,192 · 1.405% | 48/8,192 · 0.852% | 65/8,192 · 1.096% |
| 稀有中心 | 87/8,192 · 1.405% | 48/8,192 · 0.852% | 70/8,192 · 1.167% |
| 稀有实现 | 87/8,192 · 1.405% | 48/8,192 · 0.852% | 68/8,192 · 1.139% |
| 组合尾部 | 87/8,192 · 1.405% | 48/8,192 · 0.852% | 118/8,192 · 1.833% |

两种备择的联合通过分别为 8,192/8,192 和 8,192/8,192，功效下界为 **99.931%** 和 **99.931%**，门槛均为 80%。稀有事件检验基于登记分布和新物理样本的经验支持。结果是开发校准证据，正式 02.9 仍有新观测上的四阶、风险和同矩独立验收。 [完整校准](calibration.json) · [模拟分块收据](calibration-block-receipt.json)

## 新 B 队列的直接检查

扩展八项的数值是相对 D 的归一化四阶误差差上界。保留原四项判据，两种子的完整张量上界分别须严格小于零。

| 冻结种子 | 对角 | 混合 | 独立投影 | 完整张量 |
| --- | ---: | ---: | ---: | ---: |
| 2612692931 | -0.4083535 | -0.3908741 | -0.7416333 | -0.4161666 |
| 2612692932 | -0.408309 | -0.3908099 | -0.7416171 | -0.416176 |

| 物理风险 | 冻结界 | 新 B 上界 |
| --- | ---: | ---: |
| P 组 ACC–AST 平方得分风险 | 0.25 | 0.001777838 |
| P 组每维超额 NLL | 0.01 nat | 1.72312e-06 |
| G 组每维超额 NLL | 0.01 nat | 3.981515e-06 |

同矩似然差 RMSE 为 **0.014630** 和 **0.014664 nat**，该批门槛 **0.040773 nat**。已冻结的原四项具体上界见完整收据。单线程 CPU 各阶段累计 10.77 分钟，峰值 RSS 3.97 GiB。 [直接验收及原四项](calibration.json)

## 复算

从仓库根目录执行。生成物理数据需要此前登记的 TDC II 数据、源响应缓存和 Triangle 环境。逐中心和模拟分块均有校验。以下复算只使用开发 B，正式流保持封存。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tdcii_python=environments/triangle-gb/.venv/bin/python
tdcii_script=scripts/research/route-b
tdcii_out=results/research/route-b/v191-step028-risk-development-b
(cd "$tdcii_out" && shasum -a 256 -c SHA256SUMS)
"$tdcii_python" -B "$tdcii_script/verify-tdcii-risk-b.py" --verify-dir "$tdcii_out"
tdcii_scratch=$(mktemp -d)
export MPLCONFIGDIR="$tdcii_scratch/mpl"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-b.py" physical --out "$tdcii_scratch/B"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-b.py" mixture --out "$tdcii_scratch/B"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-b.py" calibrate --out "$tdcii_scratch/B"
"$tdcii_python" -B "$tdcii_script/verify-tdcii-risk-b.py" --verify-dir "$tdcii_scratch/B" --write-receipt "$tdcii_scratch/B/independent-verification.json"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-b.py" decide --out "$tdcii_scratch/B"
```
