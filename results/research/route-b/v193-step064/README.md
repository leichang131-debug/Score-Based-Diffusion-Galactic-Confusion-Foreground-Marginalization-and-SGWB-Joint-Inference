# TDC II 06.4 · 两天等臂归一化扩容

**开发验收通过，可进入 06.5 独立分层筛选。** 带入两个冻结种子的 B、同结构去 DSM 和显式分组 $E_{\rm group}$，以稠密 D 为共同基准。当前证据只覆盖两天等臂。全频带生产、90 天迁移和 DSM 的独立科学增益仍待验收。原 LC5.9 正式采样与 P6.6.6 长链继续暂停。本阶段使用开发随机流，06.5 确认流保持封存。[独立裁决](decision.json) · [冻结协议](../../../../configs/research/route-b/v193-step064/protocol.json) · [输入收据](input-freeze.json)

## 保留条件补空间的投影

在 06.3 的六个登记中心，以同一个 395 点 D 分解选择频点和补空间，构造

$$
p_{\rm proj}(y\mid\theta)=q_S(y_S\mid\theta)\,p_D(y_R\mid y_S,\theta).
$$

保留完整 Schur 条件协方差。把 $q_S$ 设为 D 的投影边缘后，分块与联合高斯密度的最大差为 $5.57\times10^{-8}$ nat。即使用物理 P 的精确五频点边缘构造投影，六个中心也只保留联合全带负四阶双迹 $H$ 的 0.3641%–0.5587%。历史锚点有一项被省略的跨日混合累积量在 P 下为 −0.04224，投影下约为零。尾部探针每中心有 256 条物理 P 和 8,192 条数值对照。99.9% 尾部仅作诊断，低事件数限制了精度。[投影收据](projection.json) · [逐源矩与跨日结果](projection-physical.json) · [独立复算](projection-independent.json)

## 归一化与参数导数

设 $C_\theta=L_\theta L_\theta^{\mathsf T}$，采用固定坐标顺序进行 Cholesky 白化 $z=L_\theta^{-1}y$。每个分组拥有组内正交方向，组间可重叠。组内各白化轴采用均值为零、方差为一的对称混合，条件方差为 $1-\delta_{gj}^2$，两个条件均值为 $\pm\delta_{gj}$。在同一分组中同时激活全部方向。用归一化组权重 $\pi_g$ 和 $\lambda=0.50$ 构造

$$
\frac{p(y\mid\theta)}{D(y\mid\theta)}
=1-\lambda+\lambda\sum_g\pi_g(\theta)
 \prod_j\frac{q_{gj}(w_{gj}^{\mathsf T}z\mid\theta)}
 {\varphi_1(w_{gj}^{\mathsf T}z)}.
$$

每组积分为一，且均值与协方差闭合于同一个 D。分组的完整四阶张量由 $K=-2\lambda\sum_{g,j}\pi_g\delta_{gj}^{4}w_{gj}^{\otimes4}$ 给出。以全部合格源的相位原子作精确 Gram 收缩，计算 $\lVert K_B\rVert_F^2-2\langle K_B,K_P\rangle$，覆盖四阶张量全部条目。小维显式四阶张量与 Gram 结果相对误差小于 $6\times10^{-15}$。实测基底的全带归一化误差为 $1.42\times10^{-14}$。连续基底、组权重、幅度、白化和雅可比均有已知答案。物理拟合实际使用冻结的有符号白化基底。在 VP 扰动下双峰位移缩放为 $\alpha_t\delta_{gj}$，可解析计算观测得分和归一化密度。[数学与数值对照](grouped-controls.json) · [实际基底对照](actual-frame-controls.json)

固定原始观测 $y$ 后，检查两个中心、三条方向、三个窗口和两份观测，再对三种分组模型及双种子逐一验证。原步长 $10^{-3},5\times10^{-4}$ 在低 ACC 全带的 ACC–AST 方向超限，Gaussian D 的最大误差为 $1.666\times10^{-3}$ nat/单位步长，分组模型两步长最大差为 $4.998\times10^{-3}$。独立 Richardson 外推把该 Gaussian 差降至 $6.83\times10^{-8}$，与二阶差分截断一致。随后按另行登记的 $1.25\times10^{-4},6.25\times10^{-5}$ 对全部 108 项复验。D 最大参考误差为 $2.607\times10^{-5}$，分组模型总得分及差分稳定性最大误差为 $7.809\times10^{-5}$，均满足原 $10^{-3}$ 门槛。[原判定](grouped-fixed-y.json) · [误差归因](acc-ast-independent.json) · [复验协议](../../../../configs/research/route-b/v193-step064/stencil-refinement.json) · [细步长结果](grouped-fixed-y-refined.json)

## 双种子同预算结果

开发面板使用 218,547 个相干双白矮星源。一个历史锚点专用于构造基底，五个物理中心参与拟合，另有五个新验证中心。每个拟合或验证中心使用 16 对 G/P，共 160 对。各窗口共享这些观测的源相位和坐标映射。每个窗口使用两组方向，其各组秩为 32、64、128。各训练臂及种子使用 192 次 Adam 更新，批大小 16。同种子的分组臂共享初始化、批次顺序、VP 扰动、模拟预算与一次终点 EMA。B 与去 DSM 唯一损失差为 DSM 项。$E_{\rm group}$ 使用完整逐源物理四阶目标与组 Gram，L 为共享基底的高斯线性对照。全部 24 个检查点、3 份训练轨迹和数值见证在重复训练中逐字节一致。[逐源与 G/P 收据](panel-receipt.json) · [训练损失、成本和梯度](training-receipt.json) · [重复训练](training-comparison.json) · [独立张量与密度复算](training-independent.json)

| 两天窗口 | 实数维度 | B 对 D 的平均完整四阶平方误差差，种子 2612930742 | 种子 2612930743 |
| --- | ---: | ---: | ---: |
| 每日 5 个散点 | 60 | −0.000333069 | −0.000287716 |
| 每日 16 点低频连续窗 | 192 | −0.00684291 | −0.00688084 |
| 每日 395 点联合全带 | 4,740 | −0.209554 | −0.189738 |

压力窗口合计 12 项，两种子平均差为 −0.106229 和 −0.106164，均通过冻结开发门槛。全带的内点、高幅低斜率 AST 两个验证中心在两个种子下均劣于 D。低 ACC、低峰频点的物理 $H_P=85.96$，两套 B 仅恢复 1.41 与 1.58，低估约 98%。这两个 B 仍降低了同一点的完整张量平方误差，表明张量范数与双迹需要分别验收。

全带 B 与去 DSM 在同一 G/P 观测上的对数密度差 RMS 分别为 $7.43\times10^{-5}$ 和 $2.07\times10^{-4}$ nat。保留两臂同预算对照。旧显式 E 在 33 个登记条件中有 18 个可执行，其中联合全带为 0/11。1% 压缩 E 沿用既有成本诊断身份，本批未重新测量。额外的声波信息诊断仅涵盖一个低 ACC 中心、两个干扰方向和每组 16 条观测。全带 D 的限制方向信息由 1.35171 降到 0.87234，适用范围是这三条登记方向。[旧显式 E 的容量与成本](legacy-E.json) · [历史 1% 压缩 E](../v191-step028-redo/README.md) · [声波方向诊断](directional-information.json)

低 ACC 验证中心的 CPU 单线程成本补测使用同一对全带 G/P。协方差已在内存中时，D 的分解中位耗时为 0.740 秒。复用因子后，D 每对密度耗时 3.61 毫秒，三个分组模型的双种子结果为 5.31–5.57 毫秒，含白化、密度和修正的观测得分。计时使用固定参数与已准备的模型头，完整 A800 调用成本沿用 06.0.8 的超限记录。[局部计时](grouped-cost.json) · [06.0.8 完整 D 资源验收](../v193-step0608/README.md)

## 复算

仓库根目录下使用 Python 3.11、NumPy、SciPy 和工程中冻结的 PyTorch 环境。以下复算只读取归档。训练、物理数据和协方差生成入口列在[脚本索引](../../../../scripts/research/route-b/README.md)。重建原始银行需要本地 TDC II 逐源输入和 06.3 稠密矩阵，发布包包含完整参数、校验收据和小型数值见证。

```bash
R=results/research/route-b/v193-step064
S=scripts/research/route-b
OUT=$(mktemp -d)
export PYTHONPATH="src:$S:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$R" && shasum -a 256 -c SHA256SUMS)
python "$S/verify-tdcii-v193-step064.py" --manifest
python "$S/verify-tdcii-v193-step064-projection-receipt.py" \
  --numerical "$R" --physical "$R" --out "$OUT/projection.json"
python "$S/verify-tdcii-v193-step064-training-receipt.py" \
  --panel "$R" --training "$R" --out "$OUT/training.json"
```
