# 06.5a.4 · 联合白化误差与独立复核

[冻结协议](../../../../configs/research/route-b/v194-step065a-joint-whitening/protocol.json) · [v1.9.4 §85–86](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.4.pdf#page=115) · [联合验算](joint-direction-review.json) · [矩阵复算](local-matrix-verification.json) · [原判账本](archive-ledger.json) · [发布文件指纹](verification.json)

协议先于复算定稿，SHA-256 为 `518ef647af12dc0e6f6f9bca738e26293a9c1e9adb96b9ca383f5f259c2f5240`。两天等臂、4,740 实维、218,547 个源、720 批、24 条探针和六个冻结模型沿用重建基准。白化、源项、算术和总上限分别为 $2\times10^{-11}$、$4\times10^{-11}$、$4\times10^{-11}$ 和 $10^{-10}$。同一冻结重建源库的源变化为零。历史源库的 SHA-256 拒绝与源项误差未获认证的记录保留。 [历史拒绝](../v193-step065a-numerical-repair/input-rejection.json)

## 数学复核

令 $F_r$ 为双分量下三角因子，$F_*$ 为同一登记尺度中精细协方差的精确因子，$E=F_r^{-1}F_*-I$，且 $\|E\|_F\le\epsilon$。$U=F_*^{-1}H$，其中 $H$ 是加权的逐源正弦和余弦矩阵。验证平稳协方差正定后，同一精细协方差给出 $HH^{\mathsf T}/2\preceq C$，所以 $UU^{\mathsf T}\preceq 2I$。

按原始二进制探针构造 $P$ 并以精确整数算 Gram 行和。其上界 $\Lambda=1.3268184020295297$ 包含非正交项。共享扰动满足 $\sum_i\|p_i^\mathsf T E U\|_2^2\le 2\Lambda\epsilon^2$。对每条探针展开四次幂，保留线性误差并上界其余三次。对该线性和用柯西不等式。逐方向绝对和与联合上界控制同一未归一化项。取较小值后除以同一个正下界 $q$，再计入三角求解与收缩算术各一次。整数开方及二进制向外舍入和 90 位十进制复算给出一致判定，采用两者结果中较宽的一侧。精确相位矩验证覆盖 9 个算例，另有 7 个非法输入拒绝算例和预算边界检查。

对五个有原矩阵的中心，重新组合七带精细 Gram 与平稳协方差，逐元素核对归档矩阵。在同一因子坐标中，独立计算 $T=F_r^{-1}(C-F_rF_r^{\mathsf T})F_r^{-\mathsf T}$ 的 Frobenius 上界 $\eta$。沿 $W(t)=\operatorname{chol}(I+tT)$ 积分，得到 $\|F_r^{-1}F_*-I\|_F\le\sqrt{1+\eta}\eta/(1-\eta)$。计算验证三角结构、正对角、左逆缺陷和前景支配关系，并用原模型矩阵重新包围每个正 $q$ 下界。原始四个控制中心的固定观测、全坐标与 96 项模型判定另由账本复现。

## 七个重点中心

表中每行有六个方向端点。归档联合界用冻结收据的因子半径。原矩阵联合界同时使用新的因子界、方向归一复核与逐源收缩。二者都按未放宽的预算评估。a-004、a-008、a-022 的原正式失败均在账本中保留。

| 中心 | 原方向通过数 | 归档联合白化上界最大值 | 原矩阵联合白化上界最大值 |
|---|---:|---:|---:|
| a-010 控制 | 6/6 | 4.5743e-13 | 2.5356e-17 |
| a-012 控制 | 6/6 | 3.6138e-12 | 5.7857e-16 |
| a-013 控制 | 6/6 | 8.8983e-13 | 1.2991e-16 |
| a-040 控制 | 6/6 | 1.3092e-12 | 1.1157e-16 |
| a-004 原正式 | 3/6 | 5.7089e-12 | 4.5054e-16 |
| a-008 原正式 | 0/6 | 7.0146e-12 | 待取原矩阵 |
| a-022 原正式 | 0/6 | 8.1919e-12 | 待取原矩阵 |

五个中心的新方向收缩与归档区间全部相交，原始 720 批系数均按清单校验。用原矩阵复核的 30 个端点全部通过，最大总上界 $3.181\times10^{-13}$。a-008 本机旧尝试的因子、协方差和归一指纹与归档不同。a-022 未找到本机原件。本轮 A800 只读 SSH 核验在握手时超时，故这两组各六项仍依赖原收据的因子、支配和收缩输入。该限制不影响对归档错误界的检查。

## 开发 A 账本与签收条件

使用 12 月 30 日晨间冻结快照，复算原终态 **17 通过、3 失败**，另有 2 项计算中、30 项待启。a-040 此次作为控制中心，单列于生产分母之外。快照核对 589 个文件及 503 项远端二进制工件清单，另对 480 个终态模型区间和 240 个坐标交叉比较重算原判。22 个有方向证据的生产中心共 132 项，候选联合界全部通过。20 个终态的 120 个新方向区间都在原区间内，无跨零。其他 360 项保持各自的原有证明与区间。

工作线 B 的数学复核和可用矩阵重放已有证据。签发总交接须补齐 a-008、a-022 原矩阵验证并等待原生产队列完成，对 52 个中心的 312 个方向及 1,248 个模型端点逐一完成独立复核。若有区间跨零，按冻结规则回退到精确收缩。运行中补收的结果另登记对应快照及哈希。工作线 D 的物理复验、开发 B、确认 A/B 尚未获准入。原 A800 作业未被修改，LC5.9 与 P6.6.6 两项原长链继续暂停。 [冻结快照](../v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence/README.md)

## 复现

从仓库根目录使用 Python 3.11 和 NumPy 1.26.4。下面两条复算命令只读仓库，输出写到新目录。矩阵与收缩重放原记录也列为输入，可在缺少大型本地工件时复算上界。使用 `shasum -a 256` 和发布指纹核对文件。

~~~sh
S=scripts/research/route-b
E=results/research/route-b/v194-step065a-joint-whitening
P=configs/research/route-b/v194-step065a-joint-whitening/protocol.json
scratch_065a=$(mktemp -d)
python3.11 -B "$S/audit-tdcii-v194-step065a-archive-ledger.py" --protocol "$P" --out "$scratch_065a/ledger.json"
cmp "$E/archive-ledger.json" "$scratch_065a/ledger.json"
python3.11 -B "$S/audit-tdcii-v194-step065a-joint-whitening.py" --protocol "$P" \
  --local-replays "$E/local-replays" --matrix-proof "$E/local-matrix-verification.json" \
  --ledger "$scratch_065a/ledger.json" --out "$scratch_065a/direction.json"
cmp "$E/joint-direction-review.json" "$scratch_065a/direction.json"
~~~

有原始矩阵与源库时，可重放五个本机中心。令 `BASE` 指向冻结控制运行目录，`PRODUCTION` 指向本机原生产目录。使用已有研究环境的 SciPy 1.13.1、mpmath 1.3.0、编译工具链，设置 NumPy 所用 BLAS 为单线程。原任务的路径均作输入，输出目录必须新建。不同机器的编译指纹和耗时可不同，应按数值区间和原数据指纹核对。

~~~sh
export PYTHONPATH="src:$S:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$S/verify-tdcii-v194-step065a-local-matrices.py" --bank "$BASE/primary" \
  --control-charts "$BASE/charts" --a004-chart "$PRODUCTION/production/worker-0/a-004/chart" \
  --out "$scratch_065a/matrix"
mkdir "$scratch_065a/fresh"
for center in a-010 a-012 a-013 a-040 a-004
do
  python3.11 -B "$S/replay-tdcii-v194-step065a-joint-whitening.py" --protocol "$P" \
    --control-runtime "$BASE" --production-runtime "$PRODUCTION" \
    --center "$center" --out "$scratch_065a/fresh/$center"
done
~~~
