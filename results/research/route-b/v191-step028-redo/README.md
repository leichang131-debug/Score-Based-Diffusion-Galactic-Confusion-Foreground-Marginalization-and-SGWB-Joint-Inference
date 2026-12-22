# 02.8 非正交字典补做与 02.9 准入

两天等臂时域、每日五个频点、60 个实坐标，沿用十参数先验和有限窗稠密高斯协方差。先登记后运行，新开发流与原 02.8、正式 02.9 和第 03 项随机流隔离。原固定八方向的两种子失败记录仍在 [第一次 02.8](../v191-step028/README.md)。[冻结协议](../../../../configs/research/route-b/tdcii-v191-step028-redo.json) · [运行登记](registration.json)

## 字典筛选

从同一 126,308 个投影逐源响应取四个合并反号的相位。仅用六个训练中心，在每个原始支撑组挑选候选，再用完整四阶 Gram 内积作非负贪婪匹配。64、128 和 256 是同一排序的三个前缀。对 24 个分层调参中心，先在物理协方差下白化，再求有振幅约束的非负最优解。完整张量平方误差按 $a^\mathsf{T}Ga-2a^\mathsf{T}b$ 与高斯比较，包含非正交交叉项。

| 方向数 | 四阶张量平方能量捕获 | 完整张量误差差单侧 90% 上界 | 似然 P95（ms） | 似然和 13 个方向得分 P95（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 99.5584% | −0.16309 | 9.54 | 51.43 |
| 128 | 99.6867% | −0.16347 | 9.68 | 57.50 |
| 256 | 99.7503% | −0.16356 | 9.56 | 65.59 |

所有秩通过当批的四类误差、导数、非负求解和调用预算，采用最小合格秩 64。这里的能量捕获按逐中心理论最优强度计算，调用时间采用预登记的确定性条件头。拟合权重的成本与风险另行复核。[筛选收据](screen.json) · [独立筛选复算](independent-screen.json) · [逐源核对](independent-source-screen.json)

## 振幅校准和同预算复验

用 38 个新拟合中心的物理四阶振幅拟合有界的总质量与方向权重。参数化保持密度正值及零均值，各高斯双峰对保持单位协方差。实际拟合另用参数得分、似然、四阶损失和 Gram 空间振幅约束。比较 D、L、完整 E、物理振幅锚、B、去 DSM 和 1% E。每个学习臂使用 600 次 Adam 更新、批量 64、终点 EMA 0.98。B 和去 DSM 在同种子下共用初始化、批次和 VP 扰动。所有拟合重放均在 CPU 上完成。[物理队列](physical-receipt.json) · [已知混合](mixture-receipt.json) · [EMA 重放](training-replay.json)

物理组 174 个新开发中心分成 38 个拟合、24 个调参、48 个分层留出和 64 个广域功效先导。生成 2,448 对 G/P，拟合使用 608 条 P。完整 E、1% E 在全部中心均有支持。相位、ACC、OMS、SGWB、观测与历史哈希查重无重合。已知同矩混合使用另一个 128/32/32 队列，每中心 16 条观测。12 个终点 EMA 与完整训练损失历史逐位复现。[数据核对](independent-physical.json) · [已知混合复算](mixture-independent.json)

## 开发结果

表中四阶为 64 个广域中心相对 D 的归一化均方误差差。ACC–AST 为同观测平方得分风险差。六阶及 q99 分别来自 48 个独立分层开发中心的 24 个投影方向及八个固定尾部方向。端到端时延在 24 个登记中心测量，包含物理协方差、白化与固定观测参数导数。

| 方法 | 对角 | 混合 | 投影 | 完整张量 | ACC–AST | 六阶 RMSE | q99 MAE | 密度 P95（ms） | 密度和 13 得分 P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 0 | 0 | 0 | 0 | 0 | 1.9771e-05 | 0.00014479 | 9.14 | 44.39 |
| L / 2612692931 | 0 | 0 | 0 | 0 | 0.0053475 | 1.9771e-05 | 0.0019826 | 9.33 | 54.02 |
| L / 2612692932 | 0 | 0 | 0 | 0 | 0.0052497 | 1.9771e-05 | 0.0019857 | 9.20 | 53.09 |
| E | -0.41346 | -0.39694 | -0.61235 | -0.42772 | 0.0024492 | 6.3334e-05 | 3.2131e-06 | 42.13 | 1298.40 |
| physics_anchor | -0.37655 | -0.36011 | -0.55468 | -0.38905 | 0.0033967 | 4.8651e-05 | 4.1703e-05 | 9.29 | 46.53 |
| B / 2612692931 | -0.37589 | -0.35978 | -0.5536 | -0.38777 | 0.003456 | 5.1294e-05 | 4.1855e-05 | 9.13 | 47.06 |
| B / 2612692932 | -0.37587 | -0.35976 | -0.55369 | -0.38773 | 0.0034014 | 5.1276e-05 | 4.2001e-05 | 9.30 | 47.16 |
| B_noDSM / 2612692931 | -0.37589 | -0.35978 | -0.5536 | -0.38777 | 0.0034559 | 5.1293e-05 | 4.1855e-05 | 9.95 | 49.35 |
| B_noDSM / 2612692932 | -0.37587 | -0.35976 | -0.55369 | -0.38773 | 0.0034014 | 5.1276e-05 | 4.2001e-05 | 9.11 | 45.77 |
| E1_diagnostic | -0.41323 | -0.39667 | -0.61183 | -0.42761 | 0.0024801 | 6.0216e-05 | 2.3313e-06 | 9.38 | 56.95 |

- 64 个广域中心上，B 两种子高估最佳同方向振幅的中心均为 23/64。同一物理四阶平方范数下，总振幅与方向分配的剩余平均误差分别约 0.17271/0.17286、0.0031699/0.003155，总振幅偏差占主导。物理振幅锚的完整四阶误差低于两个 B。B 与去 DSM 对照的四项广域均值差绝对值最大为 6.11e-08。当前开发结果没有建立 DSM 的独立增益。[振幅分解](amplitude-attribution.json) · [逐层和配对汇总](summary.json)

- B 在固定 q99 上改善，高斯 D 在选定六阶投影上误差更低。E 保留独立对照地位，1% E 继续作为压缩诊断。已知混合的 B 双种子似然差 RMSE 为 0.015231 和 0.015285 nat，门槛 0.048728 nat。[混合结果](mixture-comparison.json)

- 物理和合成样本的固定观测参数点对、VP 得分和归一化误差通过数值检查。数值独立对照的参数点对最大误差为 2.01e-13 nat。测得各阶段累计 19.91 分钟，峰值 RSS 3.79 GiB。测时和训练均为 CPU。[端到端调用](cost-and-fixed-y.json) · [密度与 VP](density-and-vp.json)

## 02.9 判定

规划先导在 64 个中心规模的 2,048 次试验中联合通过 2,048 次，单侧功效下界为 99.87%。随后以冻结的 2,048 次外层试验和每次 16,000 次整中心联合重采样核对百分位法。联合通过功效的蒙特卡洛下界为 99.76%。原四项、扩展八项、风险三组的中心化零假设错误通过率上界依次为 1.15%、0.76%、12.79%，各须 ≤5%。本轮至少一组超限。百分位校准判失败。[精确百分位复核](percentile-validation.json)

风险族的 ACC–AST 端点在 2,048 次零假设试验中错误通过 188 次，单个中心贡献了该端点 65.32% 的开发样本方差。另一个独立复算种子所得风险族上界为 12.84%。全部中心均保留，规划也未改用事后选出的样本量。[杠杆诊断](percentile-leverage-diagnostic.json) · [独立种子](independent-percentile-sensitivity.json)

**02.9 暂不准入。** 没有签发最终学习候选和正式样本量。第 03 项保留流继续封存。LC5.9 正式采样和原 P6.6.6 长链均保持暂停。本结果的直接范围为 60 维两天等臂。4,740 维和后验科学结论仍待验证。[正式裁决](decision.json) · [独立验收](independent-verification.json)

## 复算

从仓库根目录执行。完整重放需要已有的 Triangle、Torch 和 TDC II 源响应环境。归档结果的判定复算使用独立验证器。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tdcii_python=environments/triangle-gb/.venv/bin/python
tdcii_scripts=scripts/research/route-b
tdcii_redo=results/research/route-b/v191-step028-redo
(cd "$tdcii_redo" && shasum -a 256 -c SHA256SUMS)
"$tdcii_python" -B "$tdcii_scripts/verify-tdcii-v191-step028-redo.py" --stage conditional --verify-dir "$tdcii_redo"
tdcii_scratch=$(mktemp -d)
export MPLCONFIGDIR="$tdcii_scratch/mpl"
"$tdcii_python" -B "$tdcii_scripts/unit-tdcii-dictionary-fit.py"
"$tdcii_python" -B "$tdcii_scripts/run-tdcii-v191-step028-redo.py" screen --out "$tdcii_scratch/replay"
"$tdcii_python" -B "$tdcii_scripts/verify-tdcii-v191-step028-redo.py" --stage screen --verify-dir "$tdcii_scratch/replay" --write-receipt "$tdcii_scratch/replay/independent-screen.json"
"$tdcii_python" -B "$tdcii_scripts/run-tdcii-v191-step028-redo.py" calibrate --out "$tdcii_scratch/replay"
"$tdcii_python" -B "$tdcii_scripts/verify-tdcii-v191-step028-redo.py" --stage conditional --verify-dir "$tdcii_scratch/replay"
```
