# 06.5a 控制中心的独立复验

## 同协方差固定观测

每个控制中心使用归档的 16 条 G 和 16 条 P 观测。加载前核对原登记、原始数组和两个文件的 SHA-256。当前求解使用该中心的同一精细 Gram 协方差 \(\widetilde C\) 和同一注册对角均衡 \(S\)。计算覆盖原 XYZ 概率测度，保留相应雅可比。

在均衡后的坐标中，计算分别以两分量逆作用加方程残差修正和独立行三角代入得到两分量 \(\widehat z\)，再使用独立补偿积累得到方程残差区间。由 \(F\) 表示两分量因子，\(B\) 表示已认证近似逆。若 \(\rho\geq\|BF-I\|_F\)，则 \(\|F^{-1}\|_2\leq\|B\|_F/(1-\rho)\)。用该界传播残差与输入缩放除法的舍入误差。正对角精确 Cholesky 相对存储因子的误差满足 \(\|F^{-1}F_\star-I\|_F\leq\epsilon\)。如果 \(e_F\) 是存储因子坐标中的求解误差界，则精确白化误差满足

\[
 \lVert z_\star-\widehat z\rVert_2 \leq
 \frac{e_F+\epsilon\lVert\widehat z\rVert_2}{1-\epsilon}.
\]

记右侧为 \(r\)。二次型的绝对误差上界是 \(r(2\lVert\widehat z\rVert_2+r)\)。三角矩阵的对数对角项求和给出行列式误差界 \(2\sqrt d\,\epsilon/(1-\epsilon)\)。对数和及二次型点值用 70 位十进制运算，使用独立的 90 位数值已知答案检查两路包络。逐条观测保存两套估计、半径、相互区间重叠和对原固定观测数值的绝对误差。原固定观测门槛为 \(0.01\) nat。

## 正项和带符号端点

各中心六个模型的 \(q\) 保留已冻结的 \(q_{\rm lower}>0\)，独立检查模型点值和区间。沿独立方向的模型范数来自 \((u_i^{\mathsf T}v_j)^4\)。完整张量使用向量 Gram 的四次幂。对角与严格混合采用各自坐标求和，独立混合算法直接遍历所有 \(i<j\)，每项只计一次。每个模型和每类端点分别检查独立 \(q\) 区间宽与存档实际 \(q\) 点差，使用原 \(10^{-10}\) 相对门槛。冻结的 \(q_{\rm lower}\) 仍用作原误差预算中的尺度。保守的下界比真实 \(q\) 低的量单独解释为尺度安全量。

逐源四阶收缩给出 \(-2c\) 和白化、算术两项各自的界。两路均固定同一个系数库、精确协方差、原窗口和各中心的模型坐标。派生的带符号对比 \(q-2c\) 由独立 \(q\) 区间和该收缩区间组合，使用正尺度 \(q+2|c|\) 而非极小的带符号结果。数值预算已认证时，跨零区间仍按科学结论未决归档。重确立开发源库不改变以前的物理资格证据。

### 命令

从仓库根目录运行。`chart`、`P`、`S`、`LOCAL` 沿用 [复现说明](reproduction.md)。对四个控制中心各生成一组 `model-q` 收据。

~~~bash
for operation in freeze run; do
    python "$S/verify-tdcii-v193-step065a-canonical-model-geometry.py" "$operation" \
        --center "$center" --protocol "$P" --chart "$chart/chart" \
        --out "$LOCAL/canaries/$center"
done
~~~

归档汇总只读取绑定原登记的小型收据。完整矩阵仍用 [复现说明](reproduction.md) 重新生成。归档目录应包含 `charts`、`whitening` 和每个中心的 `canaries` 收据。

~~~bash
python "$S/audit-tdcii-v193-step065a-development-reference.py" \
    --protocol "$P" --evidence "$E" --out "$LOCAL/adjudication-recomputed.json"
~~~
