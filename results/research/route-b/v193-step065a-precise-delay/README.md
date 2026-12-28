# TDC II 06.5a · 高精度链路延迟复算

本轮沿用两天等臂 4,740 实维输入、原 XYZ2 坐标、源目录、相位、时窗、频带掩码和四个开发 A 控制中心。原 $10^{-10}$ 门槛及 $4\times10^{-11}$、$2\times10^{-11}$、$4\times10^{-11}$ 分项预算继续适用。开发 B、两次确认流和旧长链均未启用。原始源库 SHA-256 拒绝保留。 [冻结协议](../../../../configs/research/route-b/v193-step065a/high-precision-delay-repair.json) · [原拒绝记录](../v193-step065a-numerical-repair/input-rejection.json) · [上轮稳定响应基线](../v193-step065a-stable-response/README.md)

## 高精度实现

读取原五次 FITPACK 样条的已存储结点和系数。A 在接收历元评价各段并相加，B 在每段的更新历元逐次评价。两条路径都在各自延迟后的历元评价最后的发射链路。100 位十进制 de Boor 延迟输出拆成高低两段，直到稳定有限臂响应和 Hann 投影完成后才舍入。原空间样本与臂方向继续作为冻结输入。独立基函数递推及向外区间验证检查延迟节点，逐源标量参考检查端到端投影。

## 逐源、分带与历史高斯锚点

6,144 个接收与发射延迟标量全部通过。独立 70/100 位参考最大差 $4.30\times10^{-66}$ 秒，拆分并向外取整后的最大误差上界 $3.93\times10^{-31}$ 秒。按各自数学定义比较，两条路径的最大延迟差为 $2.38\times10^{-16}$ 秒。节点预检的计数错误已在逐源渲染前更正，修订后的账本分别记录 3,072 个路径节点和 6,144 个标量延迟。 [延迟收据](delay-nodes.json) · [预检拒绝记录](node-preflight-rejection.json) · [双分量合成测试](precise-delay-synthetic.json)

独立重读 228 个重建文件及其原坐标。全部 114 批、57,251 源通过，A/B 的最大逐源相对差由 $2.37\times10^{-10}$ 降到 $2.01\times10^{-14}$。988 个登记抽查在舍入至发布格式后与高精度参考一致。两套库原样保留了 606 个批次、分带 03、04、06 和源目录。 [逐源独立复核](independent-source-files.json) · [分区检查](partition-independent.json) · [A 资产指纹](custody-a.json) · [B 资产指纹](custody-b.json)

七个分带的两路径直接比较全部通过。最大相对 Frobenius 差为 $1.19\times10^{-17}$，最大正对角相对差为 $2.32\times10^{-12}$。与历史锚点合并验收时，两套源库各通过 5/7。以下按原分母列出与历史参考超限的弱正功率坐标。

| 分带 | A 超限 | B 超限 | A/B 最大半相对拆分 | 与历史最大相对差 |
| --- | ---: | ---: | ---: | ---: |
| 00 | 112/112 | 112/112 | $1.16\times10^{-12}$ | $1.15\times10^{-7}$ |
| 01 | 98/108 | 98/108 | $5.94\times10^{-13}$ | $2.20\times10^{-9}$ |
| 02 | 0/2 | 0/2 | $1.53\times10^{-14}$ | $6.46\times10^{-11}$ |

222 个坐标的精确方差求和确认，二进制 64 位 Gram 运算与精确算术最大相对差为 $1.42\times10^{-15}$。历史参考与新版的差异仍需要系数来源、空间响应和历史坐标的独立对账。 [七分带 A](covariance-a.json) · [七分带 B](covariance-b.json) · [222 个严格坐标](weak-and-band-pair.json) · [共同偏移复核](historical-common-shift.json)

## 四个控制中心和误差预算

原 6 个参数点、14 个窗口的稠密高斯历史复核通过 168/168，最大密度差为 3.665e-08 nat。每项使用原 66 条固定观测。 [稠密高斯锚点](dense-anchors.json)

每个中心遍历 720 批、218,547 个源，复核 4,740 个对角及 11,231,430 个严格混合坐标、历史高斯及四阶锚点，以及六个冻结模型各四类端点。端点点值差按 $q+2|c|$ 归一。同时重复原全局误差传播，并独立直接围住小的白化变化，按端点分别收缩以降低上界松弛。条件上界采用 $q$ 的保守尺度。 [有理数已知答案](local-bound-known-answer.json) · [独立实现登记](local-bound-registration.json) · [局部上界的推导](local-bound-method.md)

| 控制中心 | 对角最大相对差 | 混合最大相对差 | 端点最大正尺度点值差 | 局部系数项通过 | 局部白化项通过 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [a-010](canary-a-010.json) | 4.317e-10 | 2.655e-07 | 6.163e-12 | 24/24 | [12/24](local-bounds-a-010.json) |
| [a-012](canary-a-012.json) | 6.584e-10 | 5.163e-08 | 2.272e-11 | 24/24 | [0/24](local-bounds-a-012.json) |
| [a-013](canary-a-013.json) | 3.960e-10 | 7.571e-08 | 4.202e-12 | 24/24 | [0/24](local-bounds-a-013.json) |
| [a-040](canary-a-040.json) | 1.149e-09 | 2.606e-07 | 4.450e-11 | 24/24 | [0/24](local-bounds-a-040.json) |

四个中心的综合点值验收为 0/4，历史四阶端点相容 96/96。原全局传播中 72/96 个系数项和 0/96 个白化项满足预算。独立局部传播相应为 96/96 和 12/96。局部条件上界最大值分别为 1.187e-14 和 1.183e-08。这些界以已存储的源系数、白化矩阵、冻结权重和模型为条件。上游轨道插值、历史系数、协方差和因子构造仍缺绝对误差界。 [全局传播与独立复算裁决](decision.json)

**52 个中心暂不准入。** 分带 00 和 01 未通过历史门槛，四阶端点完整前向误差预算未获认证。各保留流继续封存，原 LC5.9 和 P6.6.6 长链继续暂停。

## 复跑入口

使用仓库 Triangle-GB Python 3.11 环境和单线程 BLAS。源库、响应数组和协方差平面位于 `data/processed/tdcii/v193-065a-precise-delay-reference/path-a` 与 `path-b`。Git 归档所有代码、协议、收据、文件指纹和分区清单。

1. 通过脚本 rebuild-tdcii-v193-step065a-precise-delay.py 的 --ordinals 运行六个登记分区。
2. 对两套输出依次运行 rebuild-tdcii-v193-step065a-precise-delay-banks.py 的 merge、bank、custody、weak 子命令。历史稠密 D 复核使用 verify-tdcii-v193-step065a-precise-delay-dense.py。
3. 对 010、012、013 和 040 运行 run-tdcii-v193-step065a-precise-delay-canary.py 、replay-tdcii-v193-step065a-precise-delay-endpoint-bounds.py 和 replay-tdcii-v193-step065a-precise-delay-local-bounds.py，再用 summarize-tdcii-v193-step065a-precise-delay.py 汇总。
