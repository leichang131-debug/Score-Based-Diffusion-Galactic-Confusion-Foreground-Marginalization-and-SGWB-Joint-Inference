# v1.9.4 · D2 第三轮五臂合成复验

工程验收通过，五臂开发比较按冻结协议完成。分层对称和弱轴单侧均未达到两层各 1% 的改善要求。选择锁保持原监督，独立合成确认未开启，D3 暂无准入。

[冻结协议](../../../../configs/research/route-b/v194-step065a-d2-round3/protocol.json) · [第二轮结果和旧失败](../v194-step065a-d2-round2/README.md) · [综合复核](closeout.json)

## 冻结实验

使用两个各含 128 个固定轴的组、原分组密度及原 B 的四项加权损失。比较原监督、等权逐轴项、旧有上限的对称逐轴项、分层对称、弱轴单侧五臂。分层原始权重按弱、强及其他轴分配 0.65、0.30、0.05。单侧臂仅将弱块的平方残差改为正部平方。用初始 Head 和第一个拟合批次匹配原逐轴项的梯度总范数，再以冻结的 $\max_{c,a} S_c q_{ca}\le 0.25$ 限制有效权重。匹配系数在 24 步中固定，只使用拟合中心。掩码属于监督信息，推断的 Head 输入沿用原参数向量。

全零、稀疏弱、混合弱和强信号分别有 6、24、48、12 个独立训练单元。幅度和重叠几何按协议交叉，每格设置两个独立重复。每单元有 6 个拟合中心及 4 个拟合外读出中心。五臂共执行 10,800 次 Adam 更新，另有恢复重放。原监督、旧逐轴项和等权臂与候选共享初始化、拟合输入、VP 扰动和更新预算。置信区间以独立训练单元为单位，在拟合外的四个中心汇总后，再用固定的交叉格和两层权重构造 Welch 下界。

## 工程验收

- **Gram。** 分层对称与弱轴单侧在固定混合权重下完成 14 个夹具、112 个带符号共同标签误差见证和 448 个分支。覆盖固定与重算权重、可行面与单侧切换。弱信号最大四阶张量变化约 $5.00\times10^{-10}$，低于原绝对门槛 $10^{-9}$。旧任意逐轴反向扰动仍复现 $1.12663\times10^{-9}$ 的超限。新签收只覆盖经认证的共同合成标签误差。
- **密度与梯度。** 原密度代码通过独立求积、矩和固定原始观测参数导数对照。首个未缩放五点差分跨越弱轴单侧项的二阶不连续点，误差 $1.73\times10^{-6}$ 超限，原收据保留。分段多项式复核解释了该残差，未缩放方向的独立分段残差最大差约 $5.01\times10^{-16}$。应用统一的方向尺度 1/4 后，仍使用原两档步长和 $10^{-6}$ 门槛，最大差分误差为 $1.16\times10^{-7}$。解析梯度与自动微分相符。
- **恢复。** 五臂同一登记单元在第 11 步序列化参数、Adam 状态、EMA 和位置。另起进程恢复后逐步记录及终态完全相同。所有开发臂通过原逐步 Adam、绝对梯度和新增梯度占比护栏。

[Gram 收据](gram.json) · [首个跨边界差分](calculus-first-stencil.json) · [分段复核收据](calculus.json) · [工程放行](advance.json)

## 开发筛选与确认

| 监督 | 稀疏弱过修正改善 | 强弱混合过修正改善 | 合并主终点的单侧 95% 下界 |
|---|---:|---:|---:|
| 原监督 | 0 | 0 | 对照 |
| 等权逐轴项 | −0.1698% | −0.0346% | 诊断对照 |
| 旧有上限对称项 | +0.7110% | −0.5058% | 诊断对照 |
| 分层对称 | +0.2827% | +0.0130% | $-1.09042\times10^{-3}$ |
| 分层弱轴单侧 | +0.3658% | +0.0134% | $-1.07770\times10^{-3}$ |

两项分层候选均通过原非劣和零目标护栏，以及本轮新增的独立弱方向探针、强信号中虚假弱轴探针护栏。两层改善均低于 1%，成对主终点下界亦未达标。弱轴单侧在稀疏层的点估计略优于分层对称，两者在混合层的差异很小。

两个分层臂在 48/48 个混合单元、12/12 个强单元及 6/24 个稀疏弱单元触及有效系数上限。混合层初始实际梯度占原逐轴匹配目标的中位数分别约为 $9.34\times10^{-8}$ 和 $9.82\times10^{-8}$。因此这轮给出的是现有稳健系数上限内的效果，混合层对称与单侧之差须按这个实际预算解读。未在观察结果后改变权重或阈值。保持仅原监督的锁，未签发确认样本量。

[逐单元及逐步收据](weak-development.json) · [候选锁](selection-lock.json)

## D3 准入

D3 还需要通过独立合成确认的正向候选、.3/.4 完整正式数值交接、同一白化坐标下 256 项物理逐轴标签的联合误差凭证，以及固定 128 轴的独立拟合、选型和复验设计。仓库绑定的归档预检为 28/52 个终态、174/312 个方向端点、672/1,248 个模型端点。沿用 $10^{-10}$ 总门槛和 $2\times10^{-11}$ 白化预算。此处为归档进度，未读取 A800 实况。物理拟合和双种子训练未启动，A800 原计算未受干预。各保留流封存，原 LC5.9 和 P6.6.6 长链暂停。

## 复算

在项目 Python 3.11 环境与仓库根目录执行。

~~~sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
S=scripts/research/route-b
P=configs/research/route-b/v194-step065a-d2-round3/protocol.json
out=$(mktemp -d)
for stage in gram calculus; do
  python -B "$S/verify-tdcii-v194-d2-r3-$stage.py" --protocol "$P" --out "$out/$stage.json"
done
python -B "$S/tdcii_v194_d2_r3_selection.py" --protocol "$P" --out "$out/advance.json"
python -B "$S/verify-tdcii-v194-d2-r3-runner.py" --protocol "$P" --advance "$out/advance.json" --phase development --out "$out/weak-development.json"
python -B "$S/tdcii_v194_d2_r3_selection.py" --protocol "$P" --advance "$out/advance.json" --out "$out/selection-lock.json"
python -B "$S/verify-tdcii-v194-d2-r3-closeout.py" --protocol "$P" --advance "$out/advance.json" --selection "$out/selection-lock.json" --out "$out/closeout.json"
~~~

[新进程重放与异常输入拒绝](reproduction.json) · [文件指纹](SHA256SUMS)
