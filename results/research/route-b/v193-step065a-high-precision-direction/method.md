# a-012/A 的数值归因与复现

令 $C_0$ 为原表示协方差、$C_f$ 为精细 Gram 合成协方差。两者均在原固定平衡坐标中使用同一个尺度和存档因子 $L$。先将已经验收的七个 Gram 分带按归档 SHA-256 重新核对。采用三段 20 位拆分和补偿乘积围住 $C-LL^\mathsf{T}$，在原因子坐标中对低三角校正 $X$ 做固定点迭代并围住残差。将 $F_r=L(I+X)$ 保存为双分量因子，包含材料化误差。参考因子与数学目标的关系为 $F_*=F_r(I+E)$，用经过认证的 $\|E\|_F$ 上界。因子对照分别使用 $C_0$ 和 $C_f$。

对 24 条固定探针，独立求解 $F^\mathsf{T}z=p$ 并围住方程残差。普通双精度和双分量求解均作用于同一个原存档因子时，两者之差隔离了求解贡献。原存档因子的最大方程残差分别为 $4.722\times10^{-14}$ 与 $1.060\times10^{-29}$。对两个参考因子保留高低分量，求解半径与因子构造半径分别传播。

对每个解码源，令 $a=c^2+s^2$ 为余弦、正弦投影的平方和，$b=2(cu+sv)+u^2+v^2$ 为投影改变后的平方和增量。登记四相位的四次均值与 $3a^2/8$ 一致，四次有符号差为 $3b(2a+b)/8$。按分带权重平方累加每源值。模型在方向 $p$ 上的系数为 $M_p=\sum_j m_j(\mathrm{axis}_j^\mathsf{T}p)^4\ge0$，端点的方向差为 $-2\sum_p M_p\Delta Q_p$。已冻结的方向分母为 $q$ 的正下界，其中 $q=\sum_p M_p^2$。独立分母核验对同一表达式用补偿投影与外向界。

对因子参考误差，记 $y_*=F_*^{-1}x$。则 $F_r^{-1}x-y_*=E y_*$。精细前景协方差是按权重累加的余弦与正弦外积半和。对称化后的解码平稳项通过补偿残差正定性证书，所以 $C_{\rm fore}\preceq C_f$。从原存档因子坐标中已认证的协方差残差 $\eta_0,\eta_f$ 得 $C_f\preceq[(1+\eta_f)/(1-\eta_0)]C_0$。将这里的比值记为 $\kappa$，精细目标取 1。另一路直接核对前景锥，两个目标均允许取 1。最终裁决保留前一个稍宽的比值。

对单一探针 $p$，令 $d=\sqrt{2\kappa}\|E\|_F\|p\|_2$，它上界了全局源加权投影增量的 $\ell_2$ 范数。用 $\ell_4\le\ell_2$ 和 Minkowski 不等式，若代表因子下四次和的上界为 $3h^4/8$，因子参考误差引起的四次和改变绝对量小于等于
$$
\frac{3}{8}d\left(4h^3+d[6h^2+d(4h+d)]\right).
$$
最后利用 $M_p$ 的上界聚合，另加表示因子间求解与收缩的记录半径。24 个探针中间量有逐项账本。用精确有理数核对有符号区间、门槛及写出浮点数的舍入方向。

## 复算入口

从仓库根目录运行。数值步骤需仓库现有的 NumPy、SciPy、mpmath 和 Clang 环境。以下两条核验命令只需要 Python 3.11+ 和 Git 中的收据。

~~~sh
s=scripts/research/route-b
r=results/research/route-b/v193-step065a-high-precision-direction
python3 "$s/verify-tdcii-v193-step065a-direction-contract.py" "$r"
python3 "$s/verify-tdcii-v193-step065a-weighted-direction.py" \
  --chart "$r/chart.json" --factor "$r/factor.json" \
  --box "$r/direction.json" --box-registration "$r/endpoint-registration.json" \
  --represented "$r/represented-direction.json" \
  --represented-registration "$r/represented-registration.json" \
  --stationary "$r/stationary.json" --stationary-registration "$r/stationary-registration.json" \
  --denominator "$r/denominator-verification.json" --out "$r/weighted-adjudication.json" --verify
shasum -a 256 -c "$r/code-SHA256SUMS"
(cd "$r" && shasum -a 256 -c SHA256SUMS)
~~~

物理重放需已冻结的本地 A 源库及已对照的高精度 Gram 数据。七个 Gram 哈希见 [Gram 收据](fine-gram.json)。同一数值环境可以按所附收据依次重建。不同机器产生的新收据须重新登记代码和数组哈希，完整分母和两条预算保持原协议。

1. 运行已有 [高精度 Gram 复算器](../../../../scripts/research/route-b/audit-tdcii-v193-step065a-fine-gram.py)，随后运行 [坐标重建器](../../../../scripts/research/route-b/rebuild-tdcii-v193-step065a-direction-chart.py)，验证原因子、权重、探针及数据包。
2. 运行 [Cholesky 对照](../../../../scripts/research/route-b/verify-tdcii-v193-step065a-refined-cholesky.py) 和 [三角求解](../../../../scripts/research/route-b/tdcii_fine_direction_solve.py)，先运行各自已知答案，再按 factor 和三份 solve 登记重放。
3. 运行 [方向收缩](../../../../scripts/research/route-b/replay-tdcii-v193-step065a-high-precision-direction.py) 和 [表示因子差收缩](../../../../scripts/research/route-b/replay-tdcii-v193-step065a-represented-direction.py)，分别先执行 freeze 再执行 run。
4. 用 [平稳项证书](../../../../scripts/research/route-b/verify-tdcii-v193-step065a-stationary-dominance.py)、[前景支配交叉证书](../../../../scripts/research/route-b/verify-tdcii-v193-step065a-foreground-dominance.py) 和 [方向分母证书](../../../../scripts/research/route-b/verify-tdcii-v193-step065a-direction-denominator.py) 重放几何控制，最后复算加权裁决。

第一次物理预检在读任何系数批次前因探针数组布局中止。重新登记前将零辅数组转为 C 连续布局，并显式选择原 $q$ 表的方向列。以上结果来自修订后重新冻结的完整运行。
