# TDC II 06.5a · 稳定有限臂响应修复

在首次物理测量前冻结双倍双精度实现、114 个替换批次、原时间与坐标、既有四个控制中心及 \(10^{-10}\) 门槛。开发 B 和两次确认流继续封存，旧 LC5.9 和 P6.6.6 长链继续暂停。原始源库 SHA-256 拒绝仍有效。[冻结协议](../../../../configs/research/route-b/v193-step065a/stable-response-repair.json) · [原拒绝记录](../v193-step065a-numerical-repair/input-rejection.json)

## 数值实现

有限臂内核使用误差补偿的高低双分量运算，链路发送与接收的相位差采用因式分解的多项式和稳定半角差。复数 QR 的 16 节点、7 谐波拟合算子分别以 70 位和 100 位十进制精度构造，高低分量导出。投影使用有限 Hann 窗的几何和，去除窗前均值，并在最后一步舍入打包坐标。沿用原 Triangle 加法延迟和 EqualArmCW 逐次延迟的两套几何快照，共用改进的响应和投影算术。冻结的源行支撑、时窗、轨道表和相位均保持。

## 全源与七个分带

完整复算 114 个批次中的 57,251 个源，保留原 SHA-256 通过的 606 个批次与三个分带。988 个逐源逐日标量 MP 对照中，稳定实现最大相对差 \(6.57\times10^{-25}\)。与前轮 19 个超限批次相比，剩余 3 个源集中在分带 00 的两个批次，A/B 最大逐源相对差为 \(2.37\times10^{-10}\)。这些点的共同延迟误差尚未得到前向认证。[完整源系数收据](coefficient-comparison.json) · [节点参考](compiled-stable-node-check.json) · [剩余源 ID](residual-source-identities.json)

两套库均复算全部七个分带，并各通过五个。精确对角方差重加总的结果如下，分母是此前已登记的失败坐标。分带 00 和 01 仍超限，分带 02 的两个旧失败坐标在两套库中均通过。

| 分带 | A 与历史超限数 | B 与历史超限数 |
| --- | ---: | ---: |
| 00 | 110/112 | 112/112 |
| 01 | 96/108 | 96/108 |
| 02 | 0/2 | 0/2 |

两条路径的整个分带矩阵最大相对 Frobenius 差为 \(1.43\times10^{-14}\)。保留历史逐坐标门槛，三份原始协方差分带仍具有原 SHA-256。[七分带 A](covariance-a.json) · [七分带 B](covariance-b.json) · [弱功率精确求和](weak-and-band-pair.json)

## 剩余误差来源

在两套几何快照中的臂方向、极化投影臂和延迟后位置为相同值。两套存储链路延迟节点的最大差为 \(2.84\times10^{-14}\) 秒，足以在源 41775012 第二天造成约 \(2.90\times10^{-10}\) 的投影差。固定原五次样条系数和结点，用 70 位和 100 位 de Boor 及路径累加检查，加法和逐次延迟之差最大约 \(2.38\times10^{-16}\) 秒。这指出旧二进制 64 位的延迟节点计算是主要剩余差异。同时，高精度样条诊断只以原表的样条系数为输入，上游轨道和插值误差仍缺可验证上界。[几何对照](stable-geometry-attribution.json) · [延迟样条对照](stable-delay-spline.json)

原六个参数节点、14 个窗口的历史稠密检查在两套稳定库上共同通过 168 项。每项均复用原 66 条固定观测，最大二次型相对差 (1.06	imes10^{-11})，最大密度差 (3.06	imes10^{-8}) nat。[历史稠密锚点](dense-anchors.json)

## 四个控制中心与准入

四个历史控制中心只用原来已归档的坐标、固定 G/P 数据及 24 个方向。检查每个中心独立的两套稠密 D 与白化、全源四阶双迹、4,740 个对角项、11,231,430 个混合项和双种子六套模型。四阶端点采用 \(q+2|c|\) 尺度以及原 \(4\times10^{-11},2\times10^{-11},4\times10^{-11}\) 分项预算。条件传播采用冻结的模型 \(q\) 作为保守尺度，逐个中心遍历 720 批、218,547 个源和每源四个相位。源系数项仅有 30/96 项通过分项预算，协方差与白化项为 0/96。最大条件上界分别是 $6.73	imes10^{-5}$ 和 $2.87	imes10^{2}$。传播范围限于两组存储系数与白化因子，原始轨道、历史系数和因子构造的误差尚无全链路证书。八个既定弱坐标的条件区间均重叠，弱坐标的点值差、总体张量量及条件误差上界各自记录。[裁决](decision.json)

| 控制中心 | 对角最大相对点值差 | 混合最大相对点值差 | 端点分量差 / 正尺度 | 系数项通过 | 白化项通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [a-010](canary-a-010.json) | 1.157e-09 | 2.364e-07 | 1.106e-11 | 18/24 | [0/24](stable-endpoint-a-010.json) |
| [a-012](canary-a-012.json) | 1.255e-09 | 5.862e-08 | 2.704e-11 | 0/24 | [0/24](stable-endpoint-a-012.json) |
| [a-013](canary-a-013.json) | 1.247e-09 | 5.856e-08 | 1.378e-12 | 6/24 | [0/24](stable-endpoint-a-013.json) |
| [a-040](canary-a-040.json) | 1.173e-09 | 2.284e-07 | 3.094e-11 | 6/24 | [0/24](stable-endpoint-a-040.json) |

控制中心综合点值验收为 0/4，固定观测高斯密度通过 4/4，历史四阶端点兼容 96/96。端点列衡量两条计算路径的点值差，使用 $q+2|c|$ 尺度。条件传播另计。

52 中心的准入仍被分带 00/01、控制中心及完整前向证书阻断。52 中心、逐轴权重校准和扩秩尚未启动。旧 SHA-256 拒绝结果、开发 B 和确认流继续保留。

## 复跑

在仓库根目录用 Triangle-GB Python 3.11 环境与 `mpmath`，单线程 BLAS，`PYTHONPATH` 包含 `src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator`。稳定源库保存在本机 `data/processed/tdcii/v193-065a-stable-reference/path-a` 和 `path-b`，Git 归档逐分区清单、源和协方差指纹、实现代码及收据。

1. 运行 `rebuild-tdcii-v193-step065a-stable-response.py --previous data/processed/tdcii/v193-065a-rebuilt-reference --out "$PART"`。可用 `--ordinals` 按冻结批次编号分区。
2. 运行 `merge-tdcii-v193-step065a-stable-partitions.py --protocol "$PLAN" --partition "$PART" --out "$MERGED" --receipt "$EVIDENCE/coefficient-comparison.json"`，然后用 `prepare-tdcii-v193-step065a-stable-bank.py` 分别组装 A/B；精确方差使用 `verify-tdcii-v193-step065a-stable-weak-bands.py`。
3. 用 `verify-tdcii-v193-step065a-rebuilt-dense-anchors.py --source "$A" --reference "$B" --out "$EVIDENCE/dense-anchors.json"` 核验历史稠密锚点。
4. 对四个登记序号分别运行 `run-tdcii-v193-step065a-stable-canary.py` 和 `replay-tdcii-v193-step065a-stable-endpoint-bounds.py`，均传入 `--source "$A" --reference "$B" --ordinal "$ORDINAL" --out "$RECEIPT"`。然后运行 `summarize-tdcii-v193-step065a-stable-repair.py --partition "$EVIDENCE"/partitions/*-partition-result.json --evidence "$EVIDENCE" --out "$NEW_DECISION"` 复核结果。
