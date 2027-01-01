# v1.9.6 · C6.1 原坐标缓存数值修复

本次使用已登记重建库的七个舍入 Gram、两天等臂每日 395 个频点与 4,740 个实坐标。在同一原始 XYZ2 坐标与 Cholesky 顺序下，比较两套已归档模型头和直接求解。[冻结协议](../../../../../configs/research/route-b/v196-first-parallel/cache-protocol.json)继承原代数、似然差、方向得分和曲率判据，验证器同时核对上级协议和本工作线的预运行指纹。

## 保留原浮点计算顺序

旧分量缓存先分别投影再加权。旧背景合并缓存把仪器噪声与背景分开投影。两者在实数运算下利用线性，但在病态白化坐标下，舍入过程不同。新版先依次求 ACC、OMS、AST、SW 谱之和，再调用原带窗投影。缓存键由参数坐标 0、1、6、7、8、9 的二进制值及输入身份构成。输入作用域沿用冻结契约，改变掩码、模型、观测、运行时或库指纹会令检查点失效。

一次只缓存已接受状态的平稳协方差，按原分带顺序重新累加七个银河系项，随后重新分解并白化。只改四个银河系参数时可命中平稳缓存，且完整协方差与白化仍随参数改变。各谱形、谱幅度和仪器参数保持可变。该缓存能够加速只改银河系四项的提议。涉及全部八个较快参数的提议仍需更细的复用路径和数值验证。

[逐点证据](raw/nodes.jsonl)保留候选、原组装直接路径和带主元 LU 的二次型、对数行列式及密度。分母为原 26 个点、四个补充点、64 条历史 G 与两条已公开 G/P。两类已登记观测的参数对比较共 21,450 项，按前轮同库与历史参考分别合并误差。[独立验收](verification.json)另检查两个模型头的可归一化混合比、两个种子的似然差及方向和曲率误差。独立模型比采用直接正态混合比公式。

[连续](raw/continuous.json)与[新进程恢复](raw/resumed.json)逐字段相同的五个后续动作核对接受和拒绝。原子保存的[检查点](raw/checkpoint.json)只记录接受参数、键与缓存内容指纹。新进程重新计算投影。十六个[反例](raw/refusals.json)覆盖输入、键、作用域和状态损坏。缓存专用的检查点位于第四个登记动作，与正式链的第 137 步恢复分开。

| 检查 | 本轮复算 | 判定 |
| --- | --- | --- |
| 静态缓存与独立直接入口 | 30/30 个全带协方差逐字节相同。66 列白化、两个模型投影、D 和 B 密度最大差均为 0。 | 同库、同坐标恒等检查通过 |
| 归一化与独立参考 | 混合比最差差 \(1.843\times10^{-14}\) nat，零修正误差为 0。直接 Cholesky 与 LU 的 21,450 项似然差最大差 \(8.350\times10^{-8}\) nat。 | 原似然差门槛通过 |
| 同库 B 方向和曲率 | 两种子最大方向误差 \(1.3143\times10^{-5}\) nat/\(u\)，缩放曲率 0.002152，含独立比值与 LU 的误差。 | 数值门槛通过 |
| 远点 21 对 25 | 同矩阵 LU 最大差 \(4.558\times10^{-8}\) nat，旧库对照最大差 \(2.174\times10^{-8}\) nat。 | 原远点门槛通过 |
| 局部计时 | 22 次缓存未命中与 30 次有意命中时，记录步骤合计中位 14.74、1.18 秒，使用并行实验期间的本机单线程。 | 划分缓存和分解开销 |

原分量与原背景合并白化差分别为 \(1.260\times10^{-9}\) 和 \(1.292\times10^{-9}\)。各自八次试验均取自已存白化向量，保存原失败。

## 原代数和历史曲率仍逐项处理

[代数归因](algebra.json)使用固定的中心与 19、25 号压力节点，对照原矩阵作用、同输入补偿点积及对称化。节点、实现与库文件身份受[代数协议](../../../../../configs/research/route-b/v196-first-parallel/cache-algebra-protocol.json)约束。补偿点积先经四个精确有理数算例检验误差包络。[补偿分块分解](algebra-refine.json)使用[独立子协议](../../../../../configs/research/route-b/v196-first-parallel/cache-refine-protocol.json)在两个历史失败节点复验同坐标的因子构造，保留原门槛和完整对照。该小面板不签发同域整体通过。

补偿点积保留原 FP64 因子时，第 25 节点的原矩阵与对称矩阵误差均仍超标。补偿分块重构因子后，19、25 两点原生代数最大残差从 \(1.120\times10^{-10}\)、\(1.132\times10^{-10}\) 回落到 \(3.962\times10^{-11}\)、\(7.866\times10^{-11}\)。两点相对原坐标的逐列白化误差为 \(1.908\times10^{-10}\)、\(2.938\times10^{-10}\)，分块因子不通过接受条件。单次分解另需 19.64、20.31 秒，计入成本。

历史第 38 条 G 的声波方向细档曲率含原 LC5.4 与 06.2 之间的参考差和跨库差。逐点、逐模板采用原误差预算，仍以 0.01 判断。原 LC5.4、跨库候选和历史 LU 项分别约为 0.00966270、0.00302499 和 \(5.0743\times 10^{-8}\)，合计 0.01268773。保留原固定 Hann、原直接路径和半径 128 的历史收据。**本轮 C6.1 同坐标缓存修复通过，C6.2a 的全量准入仍待原代数和历史曲率签收。**

## 复算

从仓库根目录运行 Python 3.11，使用项目 NumPy、SciPy 环境。把 `BANK` 指向签收的只读重建库。独立验收只读取版本化证据，不需要原始库。完整重放会核查本地 9 个库件指纹，在本机消耗约十余分钟，时间随负载变化。四个线程环境变量各取 1，当前证据属于本机 CPU 的重放，后续 A800 的独占与并发测速单列。

```sh
s=scripts/research/route-b
p=configs/research/route-b/v196-first-parallel
r=results/research/route-b/v196-first-parallel/cache
export PYTHONPATH="$PWD/src:$PWD/$s"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d)
python3 -B "$s/verify-tdcii-v196-c6-1-exact-cache.py" --protocol "$p/cache-protocol.json" --parent "$p/protocol.json" --raw "$r/raw" --runner "$s/run-tdcii-v196-c6-1-exact-cache.py" --out "$out/verification.json"
python3 -B "$s/run-tdcii-v196-c6-1-exact-cache.py" --protocol "$p/cache-protocol.json" --bank "$BANK" --out "$out/raw"
python3 -B "$s/audit-tdcii-v196-c6-1-algebra.py" --protocol "$p/cache-algebra-protocol.json" --cache-protocol "$p/cache-protocol.json" --bank "$BANK" --out "$out/algebra.json"
python3 -B "$s/audit-tdcii-v196-c6-1-algebra-refine.py" --protocol "$p/cache-refine-protocol.json" --bank "$BANK" --out "$out/algebra-refine.json"
(cd "$r" && shasum -a 256 -c SHA256SUMS)
```

两套模型头只作坐标与数值工程对照。各物理保留流继续封存，原 LC5.9 和 P6.6.6 链继续暂停。
