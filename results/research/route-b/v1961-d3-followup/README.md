# D3 固定轴物理校准补做

本轮依据 [v1.9.6.1](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.pdf) 和[本轮冻结协议](../../../../configs/research/route-b/v1961-d3-followup/protocol.json)。模型使用两天等臂、4,740 实维与两组各 128 个固定轴，混合强度 0.50，位移上限 0.97。拟合、选型、独立复验各 16 个新开发中心和 256 对 G/P。[队列登记及数值复算说明](cohort/README.md)记录两侧压力层分割、原物理基准和随机隔离。协议从旧轮继承的 “13 fit centers” 是历史弱轴规则文字，本轮按新角色分母的全部 16 个拟合中心计算中位数。原四项目标和同一初始化规则应用于本轮登记的所有臂。

## 联合可行界

[独立复算](joint-feasible-independent.json)签收 48/48。三个重点层的 18 个新中心全部有同时满足两项弱风险的严格四阶改善见证。原固定轴张量二次规划的见证已在全部中心满足约束，未触发有约束备选。最大正、负风险上界分别为 $5.101\times10^{-5}$ 和 $3.097\times10^{-23}$，最大四阶最优夹逼宽度约 $3.202\times10^{-8}$。闭包见证允许零质量，严格的风险及负四阶误差余量保证可在有限参数密度域内逼近。单中心见证刻画表达能力，条件网络仍需根据新独立复验判定。拟合器只接收[汇总凭证](joint-feasible-token.json)，逐中心见证不进入优化。

## 可复算顺序

1. 对重建库重新检查指纹，按新键生成 768 对观测。逐中心绑定同观测协方差和双分量白化，用两种逐源收缩和独立有理数复核核对 12,288 个四阶轴端点。白化误差预算为 $2\times10^{-11}$，总误差门槛为 $10^{-10}$。
2. 用拟合角色的标签选择 64 个弱轴。逐中心封装完整四阶目标的下界和同时满足两个弱轴误差上界的可行见证。正残差和负残差的归一化平方和各自不超过 $10^{-4}$。见证的四阶误差差上界须严格小于零。若纯张量最优点不满足两项弱风险条件，执行冻结的有约束备选，再通过独立区间复算。求解器未找到见证时记为未签收。训练入口使用独立审核签发的汇总凭证及拟合角色数据。
3. 五臂均用两个冻结种子，每种子每臂 192 步、每步 16 条，配对初始化、数据、VP 扰动和训练预算。保留原监督对照，再对现有逐轴辅助项、条件组尺度、分层正负监督及其组合做比较。[工程验收](fit-engineering.json)验证零初值时两种条件头输出相同，并复核五臂第 137 步 Adam/EMA 精确恢复和梯度。
4. 选型依照冻结顺序只锁定一个新候选。独立复验评估全部已登记比较，候选资格沿用选型锁。原四阶和弱轴门槛同时用于等层权和等中心主汇总，三类关注层另行检查。各层只有两个重点中心或一个其他中心，数值区间衡量误差传播。D4 另需固定轴振幅充分闭合及跨中心方向证据。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=results/research/route-b/v1961-d3-followup
scripts=scripts/research/route-b
python -B "$scripts/run-tdcii-v1961-d3-followup-feasible.py" --self-test
python -B "$scripts/run-tdcii-v1961-d3-followup-feasible.py" \
  --manifest "$work/cohort/feasible-input.json" --out "$work/joint-feasible.json"
python -B "$scripts/verify-tdcii-v1961-d3-followup-feasible.py" \
  --manifest "$work/cohort/feasible-input.json" --result "$work/joint-feasible.json" \
  --out "$work/joint-feasible-independent.json" --token "$work/joint-feasible-token.json"
~~~

原历史 SHA-256 失败记录保留。开发 B、确认 A/B 继续封存。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。
