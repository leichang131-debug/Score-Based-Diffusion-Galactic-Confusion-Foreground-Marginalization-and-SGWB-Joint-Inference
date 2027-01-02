# D3 固定轴覆盖与逐侧监督复验

本轮沿用两天等臂 4,740 实维观测、重建源库、同一完整高斯 $D$、每组 128 个冻结轴和宽度 16 的条件振幅头。原技术门槛和两套训练种子均沿用。研究设计、输入指纹与随机流见[冻结协议](../../../../configs/research/route-b/v1961-d3-coverage/protocol.json)和[执行锁](execution-lock.json)。

## 预算诊断

在已经开放的旧拟合面板，复跑原监督和可行质量监督的两个种子。第 192 步之前的训练轨迹、批次、VP 扰动和 EMA 均与原归档逐位一致。从第 137 步恢复 Adam 和 EMA 后，四组均准确复现至第 384 步。固定拟合面板保留第 48、96、192、384 步的原始头和 EMA。本段后 192 步用独立后缀随机键，指标只用于预算诊断。

EMA 的全队列等层权点估计如下。每格先列种子 19616101，再列 19616103。

| 指标 | 原监督 192 → 384 步 | 可行质量 192 → 384 步 |
|---|---:|---:|
| 相对质量距离 | .2550 / .2585 → .0943 / .0966 | .2437 / .2494 → .0772 / .0781 |
| 相对完整高斯 $D$ 的四阶差 | −1.0880 / −1.1340 → −1.6720 / −1.7174 | −1.1100 / −1.1547 → −1.7102 / −1.7443 |
| 弱轴过修正 | 2.6627 / 2.7440 → 2.4408 / 2.5926 | 1.9164 / 2.0047 → 1.3705 / 1.4640 |
| 弱轴低估 | .1582 / .1572 → .0191 / .0161 | .1576 / .1574 → .0188 / .0156 |

可行质量臂在 ACC 先验面降低了弱轴低估，但该层弱轴过修正从 .7473 / .6737 增至 1.9180 / 1.4820。旧拟合面板存在优化余量，增加训练步数仍有两侧风险的权衡。正式比较按冻结协议只使用第 192 步 EMA。[预算诊断收据](continuity.json)

## 对照设计

参考布局在每个重点层对主分层参数与 OMS 的低–低、高–高两格各取两个独立中心。定向布局在重点层各取完整的四个交叉格，并在高 ACC、极低 AST 层提前交叉安排低到中等 AST 谱指数和声波对数幅度。每套布局有 22 个独立中心，每中心 16 对 G/P。全新公共选型队列使用相同的定向分层规则。两套布局各比较三臂，分别为原监督、旧可行质量监督和正负风险分侧限幅的可行质量监督。六臂各用两个种子、192 次更新和批量 16，共 2,304 次正式更新。弱轴掩码采用旧拟合面板独立签收的 64 轴，在所有臂上共同使用。正负风险与质量项的梯度预算为 .0625、.0625 和 .125，总限幅 .25。

候选逐种子与同布局原监督对照比较。三个重点层分别要求四阶区间上界严格低于 $D$，两侧弱轴同时通过原非劣界。只有通过全部原汇总和重点层门槛的同一候选才能开启独立开发复验。D4 所需的振幅可达性闭合和独立方向归因按原协议验收。

## 公共选型与终态

两个拟合布局和公共选型队列各 22 个中心，共 **66 个中心、1,056 对 G/P、16,896 个白化轴端点**。每个中心的联合可行解均经独立复算。全部开封队列的白化误差上界最大值为 $1.721\times10^{-12}$，总误差上界最大值为 $2.6831\times10^{-12}$，分别低于原 $2\times10^{-11}$ 和 $10^{-10}$ 门槛。[数值及验收终态](closeout.json)

定向布局的分侧限幅臂通过双种子的原汇总门槛。三个重点层的完整四阶差均低于 $D$，但两个种子均存在双侧非劣失败。下表的斜杠分别隔开两种子，每组数值为候选区间上界对同布局非劣上限。

| 重点层 | 未通过指标 | 19616101 | 19616103 |
|---|---|---:|---:|
| 高 ACC、极低 AST | 弱轴低估 | .01452 对 .01388 | .01944 对 .01827 |
| ACC–AST 交叉 | 弱轴低估 | .37965 对 .36546 | .38757 对 .37841 |
| ACC 先验面 | 弱轴过修正 | 5.1335 对 5.0218 | 4.3269 对 4.2135 |

同一公共队列上，高 ACC、极低 AST 层的分侧臂四阶差从参考布局 −.00112 / −.00185 变为定向布局 −.01474 / −.01584。相应的弱轴过修正从 14.948 / 14.604 降至 4.115 / 3.315。定向原监督也改善该层，支持联合覆盖布局在这套开发面板上有贡献。该对照更换了成组的覆盖设计，无法独立归因于某一个坐标。定向分侧臂全队列等层权的可达改进仍差 61.97% / 62.85%，高 ACC、极低 AST 层仍差 40.14% / 35.67%，均超过 25% 的 D4 振幅闭合门槛。[逐中心、同布局配对与交互对照](selection.json)

四个辅助候选均未通过完整重点层门槛。[选型锁](selection-lock.json)为空，未登记独立开发复验的参数或生成观测，D4 暂缓。[独立复算](independent-audit.json)从归档权重与数值区间复核逐种子门槛。

首次前向评估在产生选型数值前因继承的独立加载器省略轴形状字段而停止。复算纯读取入口还发现锁定程序内部对同一复选布尔值使用了两个名称。两处兼容处理在[适配器收据](evaluation-adapter-lock.json)记录。前向只重新附加经过 SHA-256 和固定框架核对的轴形状，锁重放只在指定读取函数内映射布尔字段。已归档结果、权重和科学协议按其原始指纹验证。

## 复算入口

在仓库根目录使用 Python 3.11.14、仓库运行依赖及单线程 BLAS。将 `BANK` 指向已验收的重建源库，所有操作都使用新 D3 开发随机流。

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scripts=scripts/research/route-b
fit="$scripts/run-tdcii-v1961-d3-coverage-fit.py"
cohort="$scripts/prepare-tdcii-v1961-d3-coverage-cohort.py"
joint="$scripts/run-tdcii-v1961-d3-coverage-feasible.py"
audit="$scripts/replay-tdcii-v1961-d3-coverage.py"
python -B "$fit" freeze
python -B "$fit" engineering
python -B "$fit" continuity
role=fit   # 再依次执行 fit_targeted 和 selection
python -B "$cohort" register --role "$role"
python -B "$cohort" draw --role "$role" --bank "$BANK"
python -B "$cohort" isolate --role "$role"
python -B "$cohort" axes --role "$role" --bank "$BANK"
python -B "$cohort" axes-audit --role "$role"
python -B "$joint" calculate --role "$role"
python -B "$joint" verify --role "$role"
python -B "$cohort" panel --role "$role" --bank "$BANK"
python -B "$fit" fit  # 两套拟合队列齐备后，先拟合再生成选型队列
python -B "$audit" selection  # 选型队列齐备后
# 仅选型锁验证通过，才按上述队列顺序处理 independent_retest
# python -B "$audit" independent_retest
audit_dir=$(mktemp -d)
python -B "$audit" audit --out "$audit_dir/independent-audit.json"
cmp "$audit_dir/independent-audit.json" results/research/route-b/v1961-d3-coverage/independent-audit.json
```

各物理保留流继续封存。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。历史原始源库 SHA-256 失败记录保留。
