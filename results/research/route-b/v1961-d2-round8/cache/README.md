# C6.2a 节点本地白化与原矩阵残差复验

按第八轮主协议固定节点本地因子 $L_i=L_{0,i}+(5/16)(L_{c,i}-L_{0,i})$。五个参数节点（00、17、18、19、25）各复用同一组已归档的 66 个右端。每节点逐件核对原协方差、两个因子和参考白化的 SHA-256。D 与两个冻结种子（2612930742、2612930743）的 B 共用同一正对角三角因子、归一化常数和原 XYZ 测度。中心相对似然仍作诊断参考。

原矩阵核查直接施加未对称化的 $S_i^{-1}C_iS_i^{-1}$，其中 $S_i=\operatorname{diag}(\sqrt{C_{i,jj}})$ 是平衡尺度。保留原正弦和 R7 余弦探针，对原矩阵白化合同及求解残差同时检查普通 FP64、补偿内积、单次三角求解细化。已登记节点 **5/5 通过**，覆盖 330 个白化列和 160 个补偿矩阵动作。用逐列标量公式复算 D，用显式高斯分量比独立复算两个 B 头。低维已知答案控制中，高斯与分组 B 在原 XYZ 测度下的积分与 1 相差分别约 $5.8\times10^{-15}$ 和 $3.8\times10^{-15}$。

| 指标 | 五节点最大值 | 原门槛 |
|---|---:|---:|
| 逐右端白化相对误差 | $9.18413\times10^{-11}$ | $10^{-10}$ |
| 原生六项及 FP64 原矩阵动作相对误差 | $8.77172\times10^{-11}$ | $10^{-10}$ |
| 独立补偿原矩阵动作相对误差 | $8.19096\times10^{-11}$ | $10^{-10}$ |
| 两个 B 头的投影绝对误差 | $3.81963\times10^{-10}$ | $10^{-8}$ |
| 两个 B 头的对数似然比误差 | $1.21408\times10^{-10}$ nat | $10^{-7}$ nat |
| D/B 归一化绝对对数密度误差 | $1.04192\times10^{-8}$ nat | $0.01$ nat |

记录了十个已开放节点对的似然差误差，用作诊断。原 325 对的完整验收仍待执行，当前五节点耗时约 20.45 秒，含缓存文件复核和数值控制。该耗时用于本轮开发复算。

完整 C6.2a 继续未签发。已重新核对六个历史重建文件，其中 **0/6** 匹配各自历史原件。原 576 个绝对曲率预算项用精确有理数复算，**仍有 1 项超限**，最大 $0.012687733847997151$，原门槛 $0.01$，位置为零基索引方向 2、步长 2、观测列 37。保留原失败记录，物理保留流封存，原 LC5.9 和 P6.6.6 长链暂停。

## 复现入口

在仓库根目录使用含 NumPy、SciPy 的现有研究环境，令 `PYTHONPATH` 包含 `src` 和 `scripts/research/route-b`。本轮 FP64 复算设置 `VECLIB_MAXIMUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。数值执行器的 `--work` 参数指向先前的已开放缓存目录，文件名和指纹收录于子协议指向的前轮清单。执行收据独立校验只使用仓库内归档。四个故障注入均在生成验收文件前被拒绝。

```sh
protocol=configs/research/route-b/v1961-d2-round8/cache/protocol.json
parent=configs/research/route-b/v1961-d2-round8/protocol.json
runner=scripts/research/route-b/audit-tdcii-v1961-r8-c6.py
archive=results/research/route-b/v1961-d2-round8/cache

python "$runner" --protocol "$protocol" --parent "$parent" \
  --work /private/tmp/c6v1961/work --out /tmp/c6-r8-receipt.json
python scripts/research/route-b/verify-tdcii-v1961-r8-c6.py \
  --protocol "$protocol" --parent "$parent" --runner "$runner" \
  --receipt "$archive/receipt.json" --out /tmp/c6-r8-verification.json
```

[逐列数值收据](receipt.json) · [独立验收收据](verification.json) · [拒绝机制实测](negative-verification.json)
