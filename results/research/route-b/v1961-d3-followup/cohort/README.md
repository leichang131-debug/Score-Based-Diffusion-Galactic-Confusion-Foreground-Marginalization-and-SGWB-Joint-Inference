# D3 补做的独立开发队列

[冻结协议](../../../../../configs/research/route-b/v1961-d3-followup/protocol.json)沿用两天等臂、每日 395 个频点、4,740 个实维与两组各 128 条固定轴。拟合、选型和独立复验各 16 个完整中心，每中心有 16 对 G/P。每个角色包含原 13 层。ACC 先验面按 AST 对数幅度二等分，ACC–AST 交叉和高 ACC、极低 AST 两层按 ACC 二等分。焦点层两半各一中心。继承原先验与首次匹配分层规则。

[注册表](registry.json)保存首次匹配参数、各中心的独立随机键和角色。每次 G/P 配对共用同一个平稳高斯实现。重建源库、坐标与固定轴为公共确定性输入。参数、源相位、匹配高斯前景、平稳创新及原始 G/P 指纹按整中心核对。原 D3 的 39 个公开开发中心比较包括变换后的平稳实现。更早开发 A 的 52 个中心比较涵盖随机键、参数、原始观测和随机实现，其中平稳项在原始创新坐标比较。早期 06.4 登记只用于参数和随机根排除。

## 数值执行与复算

- 源库先按原登记核对 738 个文件，包括 720 批系数和 7 个细分带 Gram。
- 每中心使用 256 个投影右端的双分量白化和原双重四阶收缩。逐源处理 218,547 个已登记源。两套收缩算术区间须相交，每中心另有 4,096 个独立投影校验点。算术、白化和总相对上界分别为 $4\times10^{-11}$、$2\times10^{-11}$、$10^{-10}$。
- 第一因子验收失败后，按顺序重试补偿因子锚点及既有稠密双分量分解。重试只适用同一中心、源数据和数值门槛。历史 SHA-256 拒绝记录保留。重建库定义本轮数值目标。
- 独立有理数复算精确对照 12,288 个四阶端点的收据，签发后才传交联合可行性。全部角色的确定性证明与数据隔离单独执行。模型仅在签收后读取已经授权的角色。拟合锁定后准备选型面板，选型锁定后准备独立复验面板。

从仓库根目录运行。参考环境为 Python 3.11、NumPy 1.26.4、SciPy 1.13.1 和与原证据一致的单线程 BLAS。源库通过 `--bank` 指向已登记重建库。首次执行 `register`，随后执行 `draw`、`isolate`、`axes`、`axes-audit`。执行 `panel --role fit`、`panel --role selection` 或 `panel --role independent_retest` 时会核验上一步的授权收据。运行时输出保留各中心的已验收部分，聚合需要全分母。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b${PYTHONPATH:+:$PYTHONPATH}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/research/route-b/run-tdcii-v1961-d3-followup-cohort.py --help
~~~
