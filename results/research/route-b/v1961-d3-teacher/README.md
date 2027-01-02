# D3 拟合队列可行质量监督

[冻结协议](../../../../configs/research/route-b/v1961-d3-teacher/protocol.json)沿用两天等臂、每日 395 点、4,740 实维、每组 128 条固定轴和宽度 16 的共享条件头。拟合、选型、独立开发复验各登记 16 个中心的设计，每中心 16 对 G/P。三个重点压力层按主参数及 OMS 分层。其余十层沿用原首次匹配规则。选型只使用拟合锁定后的模型。独立开发复验必须有合格的双种子选型锁，空锁时该角色不生成参数或观测。

## 监督和验收

先在同一重建库和白化坐标下复算每个开放角色的 4,096 个四阶轴端点。数值总误差与白化预算继续采用 $10^{-10}$ 和 $2\times10^{-11}$。固定基底联合见证要求完整四阶差严格为负，且弱轴正、负风险上界各不超过 $10^{-4}$。弱轴由拟合角色的 16 个中心确定。拟合器只接收拟合角色的认证质量标签，其余角色的联合见证只用于判定可达差距。

| 臂 | 四项原损失以外的辅助目标 |
| --- | --- |
| 原监督 | 无 |
| 既有逐轴 | 原对称逐轴项 |
| 可行质量 | 按同轴 Gram 度量拟合独立认证的质量向量 |
| 双侧护栏 | 各自惩罚正、负弱风险超过 $10^{-4}$ 的部分 |
| 组合 | 可行质量和双侧护栏各占一半 |

独立随机种子、初始头、训练数据与 VP 轨迹均在种子内配对。每臂每种子 192 步，批量为 16，辅助梯度比例上限 0.25，选型只看最终 EMA。拟合面板的质量误差用于解释训练行为。合格判定使用原完整四阶对 D 和弱轴两侧非劣门槛，加入上一轮已冻结的三个重点层门槛。等层权和等中心权分别核查。

## 终态

[拟合联合见证](cohort/fit/joint-feasible-independent.json)与[选型联合见证](cohort/selection/joint-feasible-independent.json)均为 16/16。两角色共 512 对 G/P、8,192 个数值端点独立通过。最大白化和总相对误差上界分别为 $6.323\times10^{-13}$ 和 $1.992\times10^{-12}$。联合弱轴正风险的最大上界分别为 $5.024\times10^{-5}$ 和 $3.724\times10^{-5}$，全部见证给出严格的四阶改善。仅拟合角色产生 [teacher-labels.json](cohort/fit/teacher-labels.json)。

[拟合收据](fit.json)记录十份 EMA 和 1,920 个完整更新。拟合队列的等层权相对质量距离为原监督 0.2550 / 0.2585，可行质量臂 0.2437 / 0.2494，既有逐轴臂 0.1702 / 0.2193。可行质量臂略优于原监督，仍落后于既有逐轴对照。该距离是拟合诊断，实际验收同时核对完整四阶和两侧弱轴风险。

| 臂 | 选型全队列四阶均差 | 高 ACC、极低 AST 层四阶均差 | 原汇总门槛，两种子 |
| --- | ---: | ---: | --- |
| 原监督 | −1.2559 / −1.3006 | +0.0570 / +0.0505 | 通过 |
| 既有逐轴 | −1.5374 / −1.4744 | +0.0540 / +0.0617 | 未过 |
| 可行质量 | −1.2754 / −1.3186 | +0.0596 / +0.0500 | 通过 |
| 双侧护栏 | −1.1722 / −1.2084 | +0.0319 / +0.0297 | 未过 |
| 组合 | −1.1860 / −1.2235 | +0.0345 / +0.0318 | 未过 |

表中先列种子 19616101，再列 19616103，采用等层权，四阶均差相对完整高斯 D。全部臂都在高 ACC、极低 AST 层未达到严格负差，其中可行质量臂的 d3t-024 达到 +0.1172 / +0.0983，同轴可行见证为 −0.02168。可行质量臂的 ACC–AST 交叉层四阶低于 D，但种子 19616101 的弱轴过修正 2.5802 超过原非劣上限 2.5122。双侧护栏和组合在该交叉层通过两侧弱风险，两个种子的全队列和 ACC 先验面低估仍超限。高 ACC 层的条件振幅响应仍待校准。

[选型锁](selection-lock.json)为空。独立开发复验按冻结协议未启用，未登记该角色的参数或生成观测。[独立审计](independent-audit.json)复算冻结权重、原门槛、重点层和监督质量距离。[终态收据](closeout.json)记录 D4 暂缓，无新候选晋级。

## 复算入口

在仓库根目录使用原 Python 3.11.14 环境和单线程 BLAS。运行器通过 `--bank` 接收已登记的重建源库路径。对拟合或选型依次运行队列脚本的 `register`、`draw`、`isolate`、`axes`、`axes-audit`，每步带 `--role`。对每个已签收角色执行联合可行性计算及独立验证。选型阶段的联合验证沿用拟合签收时的弱轴掩码。模型面板通过 `panel --role ...` 准备，拟合之后才可准备选型面板。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=results/research/route-b/v1961-d3-teacher
scripts=scripts/research/route-b
python -B "$scripts/run-tdcii-v1961-d3-teacher-fit.py" freeze
python -B "$scripts/run-tdcii-v1961-d3-teacher-fit.py" engineering
# 对已签收数值凭证的角色，按 fit、selection 顺序执行
python -B "$scripts/run-tdcii-v1961-d3-teacher-feasible.py" --manifest "$work/cohort/$role/feasible-input.json"
python -B "$scripts/verify-tdcii-v1961-d3-teacher-feasible.py" --manifest "$work/cohort/$role/feasible-input.json"
python -B "$scripts/run-tdcii-v1961-d3-teacher-cohort.py" panel --role "$role" --bank "$BANK"
python -B "$scripts/run-tdcii-v1961-d3-teacher-fit.py" "$role"
~~~

只有选型锁有合格候选时，才对 `independent_retest` 角色执行同一生成、认证、面板及评估顺序。最终可用只读验收器从 EMA、轴数值区间和锁定证据重新生成判定。

~~~sh
audit_dir=$(mktemp -d)
python -B "$scripts/audit-tdcii-v1961-d3-teacher.py" --out "$audit_dir/independent-audit.json"
cmp "$audit_dir/independent-audit.json" "$work/independent-audit.json"
python -B "$scripts/close-tdcii-v1961-d3-teacher.py" --out "$audit_dir/closeout.json"
cmp "$audit_dir/closeout.json" "$work/closeout.json"
~~~

原历史 SHA-256 失败记录保留。开发 B、确认 A 和确认 B 继续封存。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。
