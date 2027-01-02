# D3 固定轴物理校准补做

本轮依据 [v1.9.6.1](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.6.1.pdf) 和[本轮冻结协议](../../../../configs/research/route-b/v1961-d3-followup/protocol.json)。模型使用两天等臂、4,740 实维与两组各 128 个固定轴，混合强度 0.50，位移上限 0.97。拟合、选型、独立复验各 16 个新开发中心和 256 对 G/P。[队列登记及数值复算说明](cohort/README.md)记录两侧压力层分割、原物理基准和随机隔离。协议从旧轮继承的 “13 fit centers” 是历史弱轴规则文字，本轮按新角色分母的全部 16 个拟合中心计算中位数。原四项目标和同一初始化规则应用于本轮登记的所有臂。

## 联合可行界

[独立复算](joint-feasible-independent.json)签收 48/48。三个重点层的 18 个新中心全部有同时满足两项弱风险的严格四阶改善见证。原固定轴张量二次规划的见证已在全部中心满足约束，未触发有约束备选。最大正、负风险上界分别为 $5.101\times10^{-5}$ 和 $3.097\times10^{-23}$，最大四阶最优夹逼宽度约 $3.202\times10^{-8}$。闭包见证允许零质量，严格的风险及负四阶误差余量保证可在有限参数密度域内逼近。单中心见证刻画表达能力，条件网络仍需根据新独立复验判定。拟合器只接收[汇总凭证](joint-feasible-token.json)，逐中心见证不进入优化。

## 双种子五臂验收

十份最终 EMA 和全部 1,920 步更新已归档。五臂使用相同的每层配额，各种子的选型与独立复验均保留完整 16 个中心。[选型](selection.json)无合格候选，[锁定收据](selection-lock.json)记录空选。随后按协议用同一批冻结权重完成[独立复验](independent-retest.json)，供归因使用。全部辅助臂都在各自的 192 步触及原梯度上限。固定组尺度臂各增加 12 个参数。

下表采用等层权的完整四阶误差均差，负值表示低于完整高斯 D。弱轴风险单独按两侧非劣判断。数值顺序为种子 19616101 / 19616103。

| 对照 | 选型全队列 | 独立复验全队列 | 独立复验 ACC–AST 交叉层 |
| --- | ---: | ---: | ---: |
| 原监督 | −1.278 / −1.301 | −0.245 / −0.224 | +0.368 / +0.429 |
| 既有逐轴项 | −1.316 / −1.355 | −0.207 / −0.326 | +0.456 / +0.410 |
| 条件组尺度 | −1.678 / −1.716 | −0.228 / −0.293 | +1.294 / +1.127 |
| 分层正负监督 | −1.228 / −1.219 | −0.240 / −0.198 | +0.312 / +0.386 |
| 二者组合 | −1.547 / −1.523 | −0.151 / −0.207 | +1.250 / +1.207 |

- 条件组尺度在选型的全队列四阶均差改善最大，但在两个队列的全队列弱轴过修正门槛均失败。交叉层复验的相同基底见证均差约 −0.338。组合也在该层加重了过修正。
- 分层监督减少全队列弱轴过修正，两个种子的选型弱轴低估从 0.169/0.166 增至 0.206/0.194，独立复验由 0.069/0.069 增至 0.133/0.134。原低估非劣门槛未通过。
- 高 ACC、极低 AST 层在选型的五臂两种子上均为正差。独立复验该层转负，共享头仍与同基底联合界有差距。ACC 先验面的四阶均差为负，但条件尺度与组合在独立复验的弱轴过修正超限。现有物理证据优先定位为固定轴振幅分配与监督之间的失配。对应条件参数的跨中心迁移仍有缺口。
- D4 暂缓。无候选通过登记门槛，独立方向残差没有获得可归因于旋转的准入证据。本轮比较局限于新的开发队列。

[独立综合复算](independent-audit.json)和[终态收据](closeout.json)保留上述决定。独立复算从最终 EMA 重建分组权重及逐轴质量，并用精确有理数重算张量差和弱轴区间。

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
# Use the registered rebuilt bank as the absolute BANK path.
python -B "$scripts/run-tdcii-v1961-d3-followup-fit.py" freeze
python -B "$scripts/run-tdcii-v1961-d3-followup-fit.py" engineering
for role in fit selection independent_retest; do
  python -B "$scripts/run-tdcii-v1961-d3-followup-cohort.py" panel --role "$role" --bank "$BANK"
  python -B "$scripts/run-tdcii-v1961-d3-followup-fit.py" "$role"
done
replay=$(mktemp -d)
python -B "$scripts/audit-tdcii-v1961-d3-followup.py" --out "$replay/independent-audit.json"
cmp "$replay/independent-audit.json" "$work/independent-audit.json"
python -B "$scripts/close-tdcii-v1961-d3-followup.py" --out "$replay/closeout.json"
cmp "$replay/closeout.json" "$work/closeout.json"
~~~

原历史 SHA-256 失败记录保留。开发 B、确认 A/B 继续封存。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。
