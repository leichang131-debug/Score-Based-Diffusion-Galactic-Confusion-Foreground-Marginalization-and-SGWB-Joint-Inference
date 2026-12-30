# v1.9.4 · D2 第二轮合成复验

Adam/EMA 工程复验通过，带共同张量误差凭证的合成 Gram 复验通过。新开发流完成全部登记比较，**三个正系数均未通过弱信号主终点**。候选锁保留零系数对照，未生成或开启新的独立合成确认。D3 物理拟合无准入。

[冻结协议](../../../../configs/research/route-b/v194-step065a-d2-round2/protocol.json) · [首轮失败与原门槛](../v194-step065a-d2-stability/README.md) · [D3 综合复核](closeout.json)

## 先行工程验收

| 项目 | 结果 |
|---|---|
| Adam 逐坐标上界 | 原学习率 0.008、FP64 普通 Adam、原 $\beta$、$\epsilon$ 和 EMA 保持一致。按各参数自身的更新次数施加解析逐步界和冻结舍入余量。第 24 步理论上界为 0.0097036762823，近极值合法更新为 0.0097036762135。原学习率硬上限及历史失败继续留档。 |
| Adam/EMA 独立递推和恢复 | Decimal 与 FP64 结果最大归一化差 $2.96\times10^{-16}$。第 11 步恢复在新进程精确重放完整轨迹和终态，两个参数的终态计数分别为 24、21。9 种不合法检查点均被拒绝。 |
| Gram 共同标签误差 | 用显式四阶张量与有理数收缩认证联合标签误差。固定混合权重、原秩和零岭下，10 个几何夹具、80 个扰动、640 个分支通过，包括固定与重算 $W$，以及 88 个分支的可行面切换。弱目标最大张量变化 $5.00\times10^{-10}$，低于原绝对界 $10^{-9}$。全组张量变化不超过各自原门槛的 0.501 倍。 |
| Gram 原反例 | 原 0.49 重叠角、每轴 $5\times10^{-10}$ 的反向扰动仍产生 $1.12663\times10^{-9}$ 的张量变化，高于 $10^{-9}$ 门槛。三种超出输入协议的反例均被拒绝。新结果限于有共同张量见证的合成输入。原任意逐轴扰动失败与物理标签认证缺口继续保留。 |

[Adam 收据](adam.json) · [Gram 收据](gram.json) · [先行放行收据](advance.json)

## 新弱信号开发流

先签发两项工程收据并绑定脚本指纹，再开启合成开发流。全零、稀疏非零弱、强弱混合和强信号各 12 个独立训练单元。每个单元用 6 个拟合中心、4 个拟合外读出中心。每单元 7 个臂，各 24 步，合计 8,064 次 Adam 更新。臂间共享初始化、观测和 VP 扰动。均匀轴项按拟合批次初始梯度范数匹配同系数的相对权重对照。非零弱单元包含同双迹、轴振幅独立变化的状态。

主终点为相对原监督的弱轴过修正风险。统计单位为独立训练单元，拟合外的四个中心在单元内先汇总。稀疏弱与混合弱各占一半。主测试以 $D=R_0-R_\eta-0.01R_0$ 的单侧 95% Welch 下界是否 ≥0 判定，两层各自的点改善还须达到 1%。弱信号低估、全张量及独立探针按登记非劣口径核查，全零另做绝对四阶泄漏护栏。

| 逐轴系数 $\eta$ | 稀疏弱改善 | 混合弱改善 | $D$ 的单侧 95% 下界 |
|---:|---:|---:|---:|
| 0.01 | +0.0793% | −0.0782% | $-1.40886\times10^{-3}$ |
| 0.03 | +0.3303% | −0.2357% | $-1.48647\times10^{-3}$ |
| 0.10 | +0.7348% | −0.5393% | $-1.82980\times10^{-3}$ |

三个候选的 Adam 护栏、零目标、弱信号低估、完整张量及探针非劣检查均通过。最大新增梯度比例约 0.239，低于 0.25。较大的正系数对稀疏弱层有小幅帮助，但混合弱层的过修正随系数上升。即使在 $\eta=0.10$ 的混合层中，完整张量和探针风险略有下降，逐轴过修正仍加重。冻结主终点保留了这个差异。选择锁为 baseline_only，未签发独立确认样本量。

[逐单元开发收据](weak-development.json) · [候选锁和各项统计](selection-lock.json)

## D3 准入

D3 仍需能通过新独立合成确认的正系数，以及 .3/.4 正式数值交接、同一白化坐标下 256 个逐轴物理标签的联合误差凭证、固定 128 轴的独立拟合与选型及复验设计。仓库绑定的 12 月 30 日 15:27 北京时间预检快照有 28/52 个终态、174/312 个方向端点、672/1,248 个模型端点。正式签收沿用 $10^{-10}$ 总门槛和 $2\times10^{-11}$ 白化预算，并保留原失败和回退记录。此处使用归档，未读取 A800 实时进程。

本轮在本机运行合成实验。A800 原计算未受干预，物理拟合和双种子训练未启动，各物理保留流封存，原 LC5.9 与 P6.6.6 两项长链保持暂停。

## 复算

在项目 Python 3.11 环境和仓库根目录执行。有效的 baseline_only 锁会在产生确认随机数前拒绝确认命令。

~~~sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
S=scripts/research/route-b
P=configs/research/route-b/v194-step065a-d2-round2/protocol.json
out=$(mktemp -d)
for role in adam gram; do
  python -B "$S/verify-tdcii-v194-d2-r2-$role.py" --protocol "$P" --out "$out/$role.json"
done
python -B "$S/tdcii_v194_d2_r2_selection.py" --protocol "$P" --out "$out/advance.json"
python -B "$S/verify-tdcii-v194-d2-r2-weak.py" --protocol "$P" --advance "$out/advance.json" --phase development --out "$out/weak-development.json"
python -B "$S/tdcii_v194_d2_r2_selection.py" --protocol "$P" --advance "$out/advance.json" --out "$out/selection-lock.json"
python -B "$S/verify-tdcii-v194-d2-r2-closeout.py" --protocol "$P" --advance "$out/advance.json" --selection "$out/selection-lock.json" --out "$out/closeout.json"
~~~

[独立进程重放和异常放行测试](reproduction.json) · [文件指纹](SHA256SUMS)
