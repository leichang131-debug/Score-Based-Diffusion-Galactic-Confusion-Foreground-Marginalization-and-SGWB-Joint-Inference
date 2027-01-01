# D2 三臂独立方差先导与 C6.2a 全量复验

基于 v1.9.6.1 和第八轮已归档结果，分别冻结合成方差先导、当前库 30 节点复验和历史原矩阵溯源。各自使用独立输入清单，沿用原科学与数值门槛。

- [D2 三臂独立方差先导](d2/README.md) 已完成 800 个新合成单元和 57,600 次更新。两层改善、合并下界、原非劣和逐单元检查全部通过。13 个冻结分配中最高名义功效 74.38%，对应最坏方差情景 63.13%。未签发确认样本量，未启用独立合成确认。
- [C6.2a 当前库复验](c6-current/README.md) 覆盖原 26 节点、4 个补充节点、325 对和 66 列观测，每个目标 21,450 项。D 和两个冻结 B 头的原矩阵代数、白化、配对差和差分预算逐项通过。最大白化误差和原矩阵残差分别为 $9.81557\times10^{-11}$ 和 $8.77172\times10^{-11}$。最大缩放曲率预算为 0.00336987。
- [C6.2a 历史溯源](c6-history/README.md) 复核本机登记路径下的 338 个候选与六个已知重建文件，恢复原矩阵为 0/6。A800 认证的控制套接字未出现，搜索覆盖本机。原 576 项曲率预算仍有 1 项超限，节点本地 D 在这处历史模板也超过原门槛。

D3 四项准入目前只满足 06.5a.3/.4 数据数值交接。独立合成确认、正式物理集合逐轴认证和物理角色隔离清单仍待完成。各物理保留流继续封存，原 LC5.9 和 P6.6.6 长链暂停，新增物理观测为零。

[总协议](../../../../configs/research/route-b/v1961-d2-variance-pilot/protocol.json) · [联合签收](closeout.json) · [SHA-256 文件清单](SHA256SUMS)

## 离线联合复算

从仓库根目录使用 Python 3.11 研究环境。D2 保留全部逐单元轨迹及两个重点格首末单元的 12 条三臂精确终态重放。C6.2a 联合复算读取仓库内原始节点收据、压缩参数对与差分数组及历史矩阵指纹清单。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PYTHONPATH"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=results/research/route-b/v1961-d2-variance-pilot
shasum -a 256 -c "$r/SHA256SUMS"
python -B scripts/research/route-b/close-tdcii-v1961-d2-variance-pilot.py "$r" | cmp - "$r/closeout.json"
~~~
