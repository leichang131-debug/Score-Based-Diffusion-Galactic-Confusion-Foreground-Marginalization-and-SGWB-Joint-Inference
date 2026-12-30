# v1.9.4 · D2 第四轮分块梯度预算

原系数上限下弱块更新不足。条件性的分块 Gram 认证及签收后的弱块更新诊断通过，随后完成新五臂开发筛选。**两候选均未通过冻结科学与稳定性门槛。独立确认未开启，D3 尚未准入。**

[运行前冻结协议](../../../../configs/research/route-b/v194-step065a-d2-round4/protocol.json) · [第三轮结果](../v194-step065a-d2-round3/README.md) · [综合收据](closeout.json)

## 原上限下的 Adam 影子更新

用第三轮已开放的 24 个稀疏弱、48 个混合弱单元重建输入，逐个核对指纹和原监督最终状态。将原先统一缩放改成三个块分别标定。弱块目标为本块原辅助梯度范数与原总辅助梯度范数的 10% 中较大者。强块及其他块按各自原辅助梯度标定。零弱信号场景的新增弱块目标取零。

在同一 Head、Adam 动量、批次和 EMA 状态上，分别运行原监督与候选的一步。自然状态取第 0、12 步，并在第 0 步加一个登记的约 1.5 倍弱振幅过量反例。可行性统计是一步的弱轴正残差相对改善乘 24。它用于前置筛选，完整训练以独立拟合外结果判定。混合弱层三项的中位数都须达到 1%，至少一半单元方向为正，同时通过原数值和非劣护栏。

原每块 $S_cq_{ca}\le0.25$ 时两臂均失败。混合组自然第 0 步的弱梯度目标达到率中位为 $8.25\times10^{-7}$（对称）和 $8.68\times10^{-7}$（单侧）。最大诊断改善中位数约 0.00204%。压力夹具所有 72 单元的弱过修正都实际增加，测试有效激发了目标现象。

[原上限逐单元收据](original.json)

## 分块 Gram 认证与签收后复验

原上限未通过后才开启登记的合成 Gram 流。沿用同一可观测限 $\tau=\max(10^{-9},10^{-4}\|K_{\rm ref}\|_F)$，也保留历史逐轴反向扰动超限。冻结的合成误差模型要求已证明弱块与补空间的张量支撑分离。各块误差为同一张量见证的两部分，弱块半径 $10^{-5}\tau$、补空间半径 $0.5\tau$。不合支撑、超包络或无法证明的标签被拒绝。弱块上限 $10^8$ 仅此合成域适用，强块、其他块系数上限和全梯度占比仍各按原 0.25。

固定混合权重、振幅可行域和固定系数时，证书以 $\sqrt{\|h\|^2+\sum_a Q_a |\langle T_a,h\rangle|^2}$ 控制张量误差。重算权重的干净解漂移、经加权的标签存储误差和运算舍入另计。14 个夹具、84 个带符号共享见证及 336 个分支通过，包含 128 个盒边界切换及 40 个弱单侧切换。证书最坏占原预算 63.85%，弱组张量和探针最大扰动分别约 $5.00\times10^{-10}$、$4.43\times10^{-10}$。这里的紧弱误差半径是前置声明、经合成见证复核的假设，物理端仍需独立证明。

签收后再次对已开放的归档状态测试同样的单步影子更新。

| 监督 | 混合自然第 0 步 | 混合自然第 12 步 | 混合过量压力 |
|---|---:|---:|---:|
| 分块对称 | 5.3594% | 3.5934% | 6.5960% |
| 分块弱轴单侧 | 7.2150% | 3.9496% | 6.9748% |

两臂三项均为 48/48 个单元方向正，弱块匹配比中位数为 1，非劣与实际 Adam 护栏通过。稀疏组作为次要影子诊断仍不足 1%。混合项通过后才签发新五臂开发许可。影子实验在每个共同状态标定一次，完整训练在初始拟合批次标定后固定 24 步。两种读数分别报告。

[Gram 证书](gram.json) · [签收后逐单元 Adam 复验](anisotropic.json) · [开发放行](advance.json)

## 新五臂开发流

五臂保持原 B 密度与原四项加权目标，每组 128 轴，90 个独立训练单元各跑五臂、每臂 24 步，共 10,800 次 Adam 更新。使用固定的原监督、匹配等权、旧有上限逐轴项及两套新分块候选。同一个混合弱单元的五臂在第 11 步另起进程精确恢复。完整父场景为全零／稀疏弱／混合弱／强信号 6／24／48／12。全局正部弱残差是真正晋级终点，首批影子量未替代它。

| 监督 | 稀疏弱改善 | 混合弱改善 | 合并主终点相对 1% 的单侧 95% 下界 |
|---|---:|---:|---:|
| 原监督 | 0 | 0 | 对照 |
| 匹配等权 | −0.0479% | −0.0348% | 诊断 |
| 旧有上限逐轴项 | +0.5870% | −0.6606% | 诊断 |
| 分块对称 | +0.7801% | +27.1351% | +0.015759 |
| 分块弱轴单侧 | +0.8607% | +32.0833% | +0.019030 |

两臂合并下界通过，但稀疏弱层均低于 1%。混合层低估风险由 0.319462 升至 0.326919 和 0.351678，均超过冻结允许值 0.322656。两候选各有两个混合弱单元的新增梯度占比超过 0.25，最大 0.257134 和 0.257142。等权和旧逐轴对照也出现超限，全部留在收据中。全零、强信号的弱轴泄漏、全张量、常规探针和独立弱方向探针门槛通过。未重新调系数、阈值或排除超限单元。选择锁只保留原监督，独立合成确认未开启。

[逐训练单元与梯度轨迹](weak-development.json) · [候选锁](selection-lock.json)

## D3 准入

D3 需要通过独立合成确认的候选、.3/.4 全分母正式数值交接、同一白化坐标下 256 项逐轴物理标签及联合误差凭证，以及每组 128 轴的拟合、选型和独立复验登记。仓库归档预检为 28/52 个终态、174/312 个方向端点、672/1,248 个模型端点。沿用正式的 $10^{-10}$ 总数值界及 $2\times10^{-11}$ 白化预算。未读取 A800 实况。A800 原计算未受干预，物理拟合及双种子训练未启动，各物理保留流封存，原 LC5.9 和 P6.6.6 长链继续暂停。

## 复算

在项目 Python 3.11 环境和仓库根目录运行。工程判定先于开发运行。

~~~sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
S=scripts/research/route-b
P=configs/research/route-b/v194-step065a-d2-round4/protocol.json
out=$(mktemp -d)
python -B "$S/verify-tdcii-v194-d2-r4-feasible.py" --protocol "$P" --policy original --out "$out/original.json"
python -B "$S/verify-tdcii-v194-d2-r4-gram.py" --protocol "$P" --feasibility "$out/original.json" --out "$out/gram.json"
python -B "$S/verify-tdcii-v194-d2-r4-feasible.py" --protocol "$P" --policy anisotropic --gram "$out/gram.json" --out "$out/anisotropic.json"
python -B "$S/tdcii_v194_d2_r4_selection.py" --protocol "$P" --out "$out/advance.json"
python -B "$S/verify-tdcii-v194-d2-r4-runner.py" --protocol "$P" --advance "$out/advance.json" --phase development --out "$out/weak-development.json"
python -B "$S/tdcii_v194_d2_r4_selection.py" --protocol "$P" --advance "$out/advance.json" --out "$out/selection-lock.json"
python -B "$S/verify-tdcii-v194-d2-r4-closeout.py" --protocol "$P" --bundle "$out" --out "$out/closeout.json"
~~~

[工程复跑](engineering-replay.json) · [开发复跑](development-replay.json) · [选择锁复核及越权确认拒绝](selection-replay.json) · [文件指纹](SHA256SUMS)
