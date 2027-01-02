# D3 物理拟合与独立开发复验

本轮登记见[冻结协议](../../../../configs/research/route-b/v1961-d3-physical-fit/protocol.json)，依据[v1.9.6.1](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.pdf) 和 [D3 准入收据](../v1961-d3-admission/closeout.json)。固定两天等臂 395 个频点/天、4,740 个实坐标和两组各 128 轴。每个开发角色 13 个中心、208 对 G/P。训练只使用拟合角色中 208 条 P 实现及该角色的解析标签。未生成新物理观测。

## 对照与复现

原监督保留 06.4 的完整张量、双迹、干净负对数似然与 DSM 四项。候选仅加入按拟合标签决定的双块对称逐轴损失。每个种子的两臂使用同一拟合数据、可行质量初值、批次及 VP 扰动。两种子分别配对，四臂各 192 次更新。更新只涉及由十个物理参数驱动的共享条件头。组密度、轴、混合强度与位移上限沿用原定义。候选的新增梯度范数至多为四项原损失梯度范数之和的 0.25。

[拟合输入](fit-input.json)预先登记 64 条低幅轴及块权重。[拟合收据](fit.json)和[位级复跑](fit-replay.json)绑定了四份最终 EMA 与完整更新轨迹。选型先核对两种子与原监督对照的弱轴过修正和低估，及全样本和压力层对完整协方差高斯 D 的完整张量改善。选型后锁定权重和结果，独立复验沿用同样的两臂。每个中心只贡献一份解析四阶误差。

对完整张量计算的有符号差为 $\Delta R_4=m^\mathsf{T}Gm-2b^\mathsf{T}m$。相同白化下的物理常数在误差差分中消去，所以无需显式存储四阶张量。逐中心可行解受两个归一化组概率及同一位移上界的联合约束。有理数复算同时验证可行上界和凸切面下界。逐中心最优权重仅用于拟合初值汇总与可达性诊断。

[面板收据](panel/preparation-lock.json)记录使用的原源库、白化和 24 个新诊断方向。独立方向不参与拟合或选择。双迹及诊断探针采用源遍历和两种收缩公式，报告名义白化与已签坐标之间的误差。逐轴弱风险和完整张量判决采用 D3 准入审定的数值区间。每个物理分层每角色一个中心。数值包络衡量舍入及输入误差，跨注入统计精度由后续阶段独立验证。

## 结果与 D4 去向

| 队列 | 训练种子 | 弱轴过修正 原监督 → 候选 | 弱轴低估 原监督 → 候选 | 完整四阶均差 候选−D | 压力层均差 候选−D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 选型 | 19616101 | 5.294 → 2.769 | 0.321 → 0.132 | −1.763 | −1.884 |
| 选型 | 19616103 | 6.379 → 5.440 | 0.333 → 0.134 | −1.713 | −1.829 |
| 独立复验 | 19616101 | 71.494 → 15.216 | 0.278 → 0.130 | −1.206 | −1.297 |
| 独立复验 | 19616103 | 76.447 → 24.031 | 0.275 → 0.125 | −1.200 | −1.291 |

[选型验收](selection.json)和[锁定后的独立复验](independent-retest.json)均通过两种子的冻结弱轴非劣和严格平均张量改善门槛。选型的候选逐中心分别有 13/13 和 12/13 低于 D，独立复验两种子均为 11/13。独立复验中的 `d3-028`（低 ACC 与高幅浅谱 AST 交叉）和 `d3-031`（高 ACC、极低 AST）在两种子下均高于 D。弱轴风险采用各中心自己的弱信号尺度，尤其小的物理标签会产生较大的相对风险。表内均值保留所有中心。作为事后影响诊断，仅移除高 ACC、极低 AST 的 d3-031 时，独立复验过修正由原监督的 2.79、3.23 升至候选的 5.75、7.45。正式分母继续为每组 13 个中心，验收结论沿用冻结规则。

同一 128 轴/组约束下，两个队列的逐中心可行解均有 **13/13** 证实可进一步降低四阶误差。独立复验可行解平均差值约 −2.385，候选距可行最优下界分别至少还差 **1.179、1.185**，占可达平均改善约 **49.44%、49.70%**。这里以平均差距除以平均可达改善，小信号中心的相对差另列在[独立审计](independent-audit.json)中。ACC 先验面 `d3-026` 的两种子差距尤其明显，候选约 −5.865、−5.738，同基底可行解约 −10.764。

独立探针的名义相对平方误差均值为候选 0.601、0.616，与固定轴可行见证 0.526 有差距。当前证据支持 **继续在原固定轴上校准共享振幅头，D4 暂缓**。可行见证表明幅度模型仍有明显改善空间。其容许非零探针残差，仅凭本轮不能确认剩余失配应靠旋转或联合块解决。

[终态收据](closeout.json)绑定模型、面板、完整四阶、弱轴、可行界和复算。[密度回归](density-regression.json)检查现有归一化结构、零修正与条件头导数。独立审计还用两条已开放的 06.4 原始观测复核固定观测参数方向的旧工程夹具。五个未见中心上的全似然导数验证和新结构准入属于后续验收。原开发 B、确认 A/B 等物理保留流继续封存。LC5.9 与 P6.6.6 原长链继续暂停。

## 复算入口

从仓库根目录运行。参考环境为 Python 3.11.14、NumPy 1.26.4、SciPy 1.13.1 和 PyTorch 2.14.1。复刻源面板另需原重建源库和同一 BLAS 后端。现有收据可直接复算锁定权重、解析四阶指标和角色隔离。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=results/research/route-b/v1961-d3-physical-fit
scripts=scripts/research/route-b
verify=$(mktemp -d)
shasum -a 256 -c "$work/SHA256SUMS"
python -B "$scripts/audit-tdcii-v1961-d3-physical-fit.py" --output "$verify/independent-audit.json"
cmp "$verify/independent-audit.json" "$work/independent-audit.json"
python -B "$scripts/verify-tdcii-v1961-d3-density.py" --out "$verify/density-regression.json"
cmp "$verify/density-regression.json" "$work/density-regression.json"
python -B "$scripts/close-tdcii-v1961-d3-physical-fit.py" --out "$verify/closeout.json"
cmp "$verify/closeout.json" "$work/closeout.json"
~~~
