# v1.9.4 · 06.5a D2 固定轴合成稳定性复验

本轮完成开发筛选、独立合成复验和 D3 准入审查。**冻结网格未筛出可晋级的正轴损失系数。** D3 物理拟合仍无准入。本轮在本机执行。已固定的 06.4 基底只用于几何对照，标签、观测和优化随机流均为本轮合成。A800 原计算未受干预。物理拟合与双种子训练继续等待数值交接。开发 B、确认 A/B 封存，原 LC5.9 和 P6.6.6 长链暂停。

[冻结协议](../../../../configs/research/route-b/v194-step065a-d2-stability/protocol.json) · [原 D1/D2 复核](../v194-step065a-d1-d2/README.md) · [v1.9.4 方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.4.tex)

## 冻结设置

沿用两个各含 128 轴的组和原分组密度。两天等臂 4,740 维帧以已登记指纹的固定轴参与对照。每个合成中心用

$$
S_c=\max\left(\sum_a b_{ca}^2,10^{-12}\right),\qquad
W_{c,aa}=\frac{1}{\max\{b_{ca}^2,10^{-12},S_c/256,u_{ca}^2\}} .
$$

$u_{ca}$ 是固定的逐轴绝对标签半径，精确已知答案取零。追加项为
$\eta\operatorname{mean}_{c,a}[W_{c,aa}(Gm_c-b_c)_a^2]+\rho\operatorname{mean}_{c,a}(m_{ca}^2)$。
$\eta$ 网格为 $0,0.01,0.03,0.10$，$\rho$ 网格为 $0,10^{-8},10^{-4}$。沿用原完整张量、双迹、干净似然和 DSM 损失及其系数。固定 $\pi$ 的单中心 Decimal oracle 用 $S_c/256$ 转换附加项系数。根据张量及独立方向的扰动稳定性选最低合格岭值。强信号全张量和独立探针分别用预登记的 1% 相对或 $10^{-4}$ 绝对非劣容差。弱信号正超额残差平方风险至少改善 1% 才能选入独立流。

## 梯度、Adam/EMA 和精确恢复

- **梯度通过。** 原 06.4 Head 按相同合成批次、VP 扰动和参数初值比较 12 套系数。B 使用实际加权目标做完整优化更新，另以 $E_{\mathrm{group}}$ 和去 DSM 的原加权目标做梯度对照。开发流中，两档有限差分的最坏误差为 $5.24\times10^{-9}$。使用真实共享 Head 的解析梯度与自动微分最大差为 $6.85\times10^{-7}$，均低于原 $10^{-6}$ 门槛。
- **更新护栏未通过。** 原零系数对照的 240 个计划步中有 146 步超过冻结的 $0.00800000001$，最大坐标更新 0.00889422。所有候选触发同一护栏。各候选均在第 11 步序列化模型、Adam 状态、EMA 和位置，另起进程续跑后与连续运行完全一致。外来范围、错误位置和损坏的检查点均被拒绝。
- **效果门槛未通过。** $\eta=0.01,0.03,0.10$ 对弱信号的改善分别约为 0.0000824%、0.000245%、0.000853%。最佳 $\eta=0.10$ 的均值从 0.98263771 降到 0.98262933。三档候选的强信号非劣检查均通过，弱信号均低于冻结的 1% 门槛。
- **Adam 解释。** 登记时误把学习率 0.008 当成普通 Adam 每坐标的硬上限。偏差修正后，一阶矩与二阶矩开方的比值可以大于 1。对本次 24 步、$\beta=(0.9,0.999)$，Cauchy–Schwarz 上界约为 0.009704。该值用于解释观测结果。原冻结上限和失败判定保留。

[开发优化器原始收据](optimizer-development.json)

## 病态 Gram 和完整张量反例

固定 $\pi$ 的 Decimal 可行面枚举与显式四阶块收缩使用同一归一化目标。开发流 12 个系数组合、每个 8 个夹具均满足登记检查。条件数约 $10^8$ 的近奇异 Gram，在标签施加 $5\times 10^{-10}$ 的反向扰动后，零岭系数最多移动约 0.025，张量范数移动约 $5.00\times10^{-6}$，独立探针约 $1.89\times10^{-6}$，均低于当例冻结的 $1.97\times10^{-5}$ 界。精确重复的轴仍有 128 维零空间，记录系数变化并按张量和探针验收。该等价性只覆盖已测的四阶量。遗漏方向反例的轴残差为零，全张量残差为 0.07。容量反例仍超过固定模型的双迹上限。正岭减少单个系数敏感度，同时引入干净张量偏差。各 $\eta$ 下均优先保留 $\rho=0$。

[开发 Gram](gram-development.json) · [独立 Gram](gram-confirmation.json)

## 独立合成流

开发收据首先锁定为 $\eta=\rho=0$ 对照。三个独立子任务读取该锁和已绑定的开发指纹，使用异于开发流且彼此独立的合成键。独立密度脚本也单独检查已加上限的逐轴项的解析梯度、自动微分和两档差分。

- **归一化和梯度通过。** 归一化最大误差 $6.62\times10^{-14}$，协方差最大误差 $6.67\times10^{-14}$，四阶求积相对差 $3.76\times10^{-13}$，固定原始观测的梯度最大差 $9.02\times10^{-10}$。保留 VP 终端零修正和 4,740 维固定几何检查。新增逐轴项在振幅坐标的梯度范数比最高 1.961，低于理论值 2。
- **恢复通过，独立更新护栏仍失败。** 零系数对照第 11 步恢复完全一致。138/240 步超过冻结上限，最大 0.00940862。
- **独立 Gram 7/8 通过。** 弱信号重叠夹具在两种权重策略和两个扰动符号下，完整四阶张量移动 $1.12663\times10^{-9}$，超过 $10^{-9}$ 门槛。独立探针移动 $6.24\times10^{-10}$。对组间旋转 $\phi=0.49$，两轴 Gram 非对角为 $c=\cos^4\phi$。反对称标签扰动的张量范数 $\sqrt{2}\epsilon/\sqrt{1-c}$ 解析复现这次超限。独立流未用于补选系数或正则。

[开发锁](selection-lock.json) · [独立优化器](optimizer-confirmation.json) · [独立密度](density-confirmation.json) · [综合复核](closeout.json)

## D3 准入

已归档的 .3/.4 紧凑预检是 12 月 30 日 15:27 北京时间的快照，记录 28/52 个终态、174/312 个方向端点、672/1,248 个模型端点，尚缺 24 个终态、138 个方向端点和 576 个模型端点。原失败 a-004、a-008、a-022 留档。D3 需要完整原件、两份独立数值证据、已解决的回退项和另外签发的正式放行收据，沿用 $10^{-10}$ 总门槛及 $2\times10^{-11}$ 白化预算。该快照用于核查归档，服务器实时进度未读取。[正式交接预检](../v194-step065a-bc-readiness/README.md)

当前没有合格的正轴项候选。下一轮需要事前登记适用于 Adam 动量的更新护栏，以及能检验弱轴过修正改善的合成设计，再验证正系数。物理端须准备同一白化坐标下 256 个逐轴物理投影和误差认证，登记独立拟合、选型和复验流，并在固定 128 轴下锁定损失尺度、候选数与同预算对照。已归档的 52 个中心用于失配归因。

## 复算

从仓库根目录运行，使用已安装项目依赖的 Python 3.11。固定线程数后，先生成开发收据和锁，再复跑锁定的独立合成实验。

~~~sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
scripts=scripts/research/route-b
protocol=configs/research/route-b/v194-step065a-d2-stability/protocol.json
out=$(mktemp -d)
for role in optimizer gram; do
  python -B "$scripts/verify-tdcii-v194-d2-stability-$role.py" --phase development --protocol "$protocol" --out "$out/$role-development.json"
done
python -B "$scripts/tdcii_v194_d2_stability_selection.py" --protocol "$protocol" --out "$out/selection-lock.json"
for role in optimizer gram; do
  python -B "$scripts/verify-tdcii-v194-d2-stability-$role.py" --phase confirmation --protocol "$protocol" --selection "$out/selection-lock.json" --out "$out/$role-confirmation.json"
done
python -B "$scripts/verify-tdcii-v194-d2-stability-confirmation.py" --protocol "$protocol" --selection "$out/selection-lock.json" --out "$out/density-confirmation.json"
python -B "$scripts/verify-tdcii-v194-d2-stability-closeout.py" --protocol "$protocol" --selection "$out/selection-lock.json" --out "$out/closeout.json"
~~~

新进程从开发流到综合复核重新生成七份收据，均逐字节一致。变更协议、选择锁或其绑定的开发收据会被拒绝。[复跑指纹](reproduction.json) · [非法输入拒绝收据](density-refusals.json) · [文件指纹](SHA256SUMS)
