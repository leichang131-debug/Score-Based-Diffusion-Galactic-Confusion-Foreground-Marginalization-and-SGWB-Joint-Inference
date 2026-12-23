# 正式 02.9 独立筛选

**正式 02.9 通过，可进入 02.10 交接验收。** 02.10 需依据独立复算、冻结清单、完整分母和统计收据完成交接。 第 03 项及其后续保留随机流继续封存。LC5.9 正式采样和原 P6.6.6 长链继续暂停。范围为两天等臂时域、每日五个频点、60 个实坐标和冻结十参数域。 [正式协议](../../../../configs/research/route-b/tdcii-v191-step029-formal.json) · [裁决](decision.json)

## 正式队列与验收口径

锁定的广域队列包含 512 个新参数中心，每中心 32 对 G/P，共 16,384 对。G/P 共享同一对的 ACC、OMS、SGWB 实现，逐源 P 随机相位与匹配高斯 G 源系数分别生成。两套 B 权重与 D 使用同一观测，逐源投影沿用 126,308 个目录源。新参数、新观测、源相位和 24 条审计投影与开发数据查重。另生成 64 个新同矩混合中心，每中心 16 次，使用两套冻结同矩权重。 [物理收据](physical-receipt.json) · [混合收据](mixture-receipt.json)

按照 v1.9.1，16,000 次普通线性百分位重采样的索引同时用于两种子与各检验族。矩按中心各一行，风险先在每中心对配对实现和两种子取平均。单侧尾概率为原四项 \(0.05/4\)、扩展八项 \(0.05/8\)、物理风险 \(0.05/24\)。上界均含登记的数值允许量。独立开发 B 的最坏错误通过率上界为 1.833%，两种备择功效下界均为 99.931%。正式队列沿用这份校准收据。 [正式重采样与验收](screening.json)

## 四阶结果

下表是相对稠密高斯 D 的归一化误差差上界。原四项和扩展八项要求上界均不大于零，完整四阶张量的两个上界须严格负。

| 种子 | 原对角 | 原混合 | 扩展对角 | 扩展混合 | 独立投影 | 完整张量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2612692931 | -0.4504593 | -0.4334665 | -0.4421526 | -0.4254746 | -0.4113306 | -0.4445888 |
| 2612692932 | -0.4502638 | -0.4333724 | -0.4420914 | -0.425323 | -0.4113129 | -0.4444199 |

## 物理风险与同矩混合

两列种子上界为描述性结果。正式门槛应用于种子平均后的同观测配对风险。

| 端点 | 均值 | 验收上界 | 冻结门槛 | 种子 2612692931 上界 | 种子 2612692932 上界 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P ACC–AST 平方得分风险 | -0.0003806467 | 0.00225129 | 0.25 | 0.002281963 | 0.002226875 |
| P 每维超额 NLL | -7.896211e-07 | 2.122643e-06 | 0.01 | 2.128755e-06 | 2.117545e-06 |
| G 每维超额 NLL | 6.474622e-07 | 3.954216e-06 | 0.01 | 3.946354e-06 | 3.964786e-06 |

同矩混合近远点对合并似然差 RMSE 分别为 **0.019055** 和 **0.019113 nat**，本批上限 **0.047017 nat**。近点和远点分别列于正式收据。三项物理风险上界均为正，支持广域非劣。ACC–AST 端点的最高杠杆中心（零基索引 289）占中心平方离差的 30.70%，逐一去除单个中心后的均值跨零。正式裁决保留全部中心。 [四组门槛及样本分母](screening.json) · [杠杆诊断](risk-and-tail-diagnostics.json)

## 六阶、尾部与数值复算

完整非正交 Gram 张量、24 条新投影、64 条字典方向以及 8 条固定尾部方向均保留逐中心值。六阶独立投影 RMSE 为 D 的 6.019195e-06，两个 B 种子为 2.783905e-05 和 2.779692e-05。折叠 q99 的八个角色平均绝对误差为 D 的 0.0001156448，两个 B 种子为 2.815846e-05 和 2.816801e-05。广域队列包含 仅低 ACC 0 个, 仅高幅低斜率 AST 0 个, 交叉 0 个, 其他 512 个。冻结分位域将 ACC 的下端设为 3、AST 斜率的下端设为 −0.4，低 ACC 和高幅低斜率条件仅与域边界相接。该分层按签发协议作为描述性诊断，另列的压力流未启用。02.10 应在交接清单保留这一覆盖限制和六阶误差。 [六阶、尾部与杠杆](risk-and-tail-diagnostics.json)

独立复算检查了冻结模型、生成与历史查重、整中心重采样的实际索引、所有上界和适用判定。首次复算的观测哨点误触发了程序额外设定的绝对阈值。已查明差异来自从重建响应计算的 SGWB 分量协方差根，G/P 共享该分量。复算沿用冻结的绝对容差 1e-09，G/P 重建最大差为 1.114764e-10。归档观测和潜在随机流仍作逐字节校验。16 个固定观测数值审计中心的最大得分有限差分误差为 5.265628e-06。单线程 CPU 各阶段累计 7.02 分钟，峰值 RSS 3.68 GiB。当前证据范围是 60 维物理与统计筛选，4,740 维迁移及十参数后验改善另待验证。 [独立验收](independent-verification.json)

## 复算

从仓库根目录执行。独立复算使用 Triangle 环境、此前登记的 TDC II 输入与源响应缓存，复建观测哨点。执行器仅有正式 02.9 入口。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tdcii_python=environments/triangle-gb/.venv/bin/python
tdcii_script=scripts/research/route-b
tdcii_out=results/research/route-b/v191-step029-formal
(cd "$tdcii_out" && shasum -a 256 -c SHA256SUMS)
"$tdcii_python" -B "$tdcii_script/verify-tdcii-formal-029.py" --verify-dir "$tdcii_out"
tdcii_scratch=$(mktemp -d)
export MPLCONFIGDIR="$tdcii_scratch/mpl"
"$tdcii_python" -B "$tdcii_script/run-tdcii-formal-029.py" physical --out "$tdcii_scratch/029"
"$tdcii_python" -B "$tdcii_script/run-tdcii-formal-029.py" mixture --out "$tdcii_scratch/029"
"$tdcii_python" -B "$tdcii_script/run-tdcii-formal-029.py" screen --out "$tdcii_scratch/029"
"$tdcii_python" -B "$tdcii_script/verify-tdcii-formal-029.py" --verify-dir "$tdcii_scratch/029" --write-receipt "$tdcii_scratch/029/independent-verification.json"
"$tdcii_python" -B "$tdcii_script/run-tdcii-formal-029.py" decide --out "$tdcii_scratch/029"
```
