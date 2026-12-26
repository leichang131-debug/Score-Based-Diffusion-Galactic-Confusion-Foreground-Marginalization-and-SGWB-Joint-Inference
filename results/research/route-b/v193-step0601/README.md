# v1.9.3 · 06.0.1 同观测完整高斯基准

**06.0.1 通过，可以进入 06.0.2 相干逐源模拟的开发。**

G、P 沿用第 05 项两天等臂时域的原观测。每日五频点，三通道的实部与负虚部共 60 个实坐标。 \(D\) 在该坐标上包含完整有限窗协方差，\(B_1\) 和 \(B_2\) 共享同一高斯参照和十参数先验。 归档的 \(B_1\) 使用种子 2612692931，新增同观测 \(B_2\) 使用独立权重 2612692932。 [执行方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.3.pdf) · [冻结协议](../../../../configs/research/route-b/v193-step0601/README.md) · [原 \(B_1\) 链](../v191-step05-acc-confirmations/README.md)

## 冻结输入和数值验收

校验 67 项文件指纹和两套观测的原始及缩放后指纹，按源 ID 复核 126,308 个响应源。预置的七类输入变化均被拒绝。提议与接受随机数分别用独立 PCG64 状态，按方法、运行阶段、G/P 和链号派生。 有关单独预留的物理确认根，验收状态见 [归档收据](archive-verification.json)。 [协议校验](protocol-verification.json) · [目标清单](../../../../configs/research/route-b/v193-step0601/targets.csv) · [随机流](../../../../configs/research/route-b/v193-step0601/streams.json)

在 26 个归档参数点与 64 条历史 G 上复核 20,800 次点对。 两种 60 维 D 实现的最大差值误差约 \(4.55\times10^{-13}\) nat，方向得分误差约 \(1.16\times10^{-10}\) nat/\(u\)， 最大尺度化曲率误差约 \(2.38\times10^{-7}\)。相同坐标下，三种方法各自对独立实现的最大密度差（8 条 G/P、30 个参数点）不超过 \(4.55\times10^{-13}\) nat。 旧 LC5.4 归档的固定 XYZ 雅可比 \(20\log 6\) 只在核对旧绝对密度时转换。 [误差预算](../../../../configs/research/route-b/v193-step0601/README.md#数值误差预算) · [数值预检](numerical-preflight.json)

## 直接链、调用次数与耗时

所有短链与独立断点测试使用四链各 1,024 步及第 137 步恢复。极低 AST、低 ACC 且高 AST、银河谱第二斜率上尾均核查双向穿越。 P 的 \(B_2\) 在短链里未访问更深的 ACC < 0.03，作为补充诊断登记。 [D 短链](D/short/) · [B2 短链](B2/short/) · [压力区](stress-traversal.json)

| 目标 | 批次 | 观测 | 每链步数 | 似然调用 | 采样秒数 | 最大 Rhat | 最小 bulk / tail ESS | 最少跨越 | 验收 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D | 正式 | G | [12,288](D/formal/G/checkpoint-12288.npz) | 49,156 | 850.41 | 1.00207 | 2399.6 / 1316.4 | 152 | [通过](D/formal/G/independent-verification.json) |
| D | 正式 | P | [12,288](D/formal/P/checkpoint-12288.npz) | 49,156 | 852.18 | 1.00280 | 2453.4 / 1513.7 | 166 | [通过](D/formal/P/independent-verification.json) |
| D | 复核 1 | G | [12,288](D/confirmation_1/G/checkpoint-12288.npz) | 49,156 | 1648.36 | 1.00196 | 2611.0 / 1739.0 | 142 | [通过](D/confirmation_1/G/independent-verification.json) |
| D | 复核 1 | P | [12,288](D/confirmation_1/P/checkpoint-12288.npz) | 49,156 | 1650.91 | 1.00162 | 3046.8 / 2098.0 | 189 | [通过](D/confirmation_1/P/independent-verification.json) |
| D | 复核 2 | G | [12,288](D/confirmation_2/G/checkpoint-12288.npz) | 49,156 | 1654.11 | 1.00175 | 2543.1 / 1496.4 | 140 | [通过](D/confirmation_2/G/independent-verification.json) |
| D | 复核 2 | P | [12,288](D/confirmation_2/P/checkpoint-12288.npz) | 49,156 | 1653.30 | 1.00229 | 2620.5 / 1449.5 | 166 | [通过](D/confirmation_2/P/independent-verification.json) |
| B2 | 正式 | G | [12,288](B2/formal/G/checkpoint-12288.npz) | 49,156 | 872.81 | 1.00324 | 2907.0 / 2072.3 | 142 | [通过](B2/formal/G/independent-verification.json) |
| B2 | 正式 | P | [12,288](B2/formal/P/checkpoint-12288.npz) | 49,156 | 872.17 | 1.00176 | 2230.8 / 1399.8 | 162 | [通过](B2/formal/P/independent-verification.json) |
| B2 | 复核 1 | G | [12,288](B2/confirmation_1/G/checkpoint-12288.npz) | 49,156 | 1678.76 | 1.00349 | 2775.8 / 1743.8 | 130 | [通过](B2/confirmation_1/G/independent-verification.json) |
| B2 | 复核 1 | P | [12,288](B2/confirmation_1/P/checkpoint-12288.npz) | 49,156 | 1673.63 | 1.00183 | 3263.3 / 2306.8 | 184 | [通过](B2/confirmation_1/P/independent-verification.json) |
| B2 | 复核 2 | G | [12,288](B2/confirmation_2/G/checkpoint-12288.npz) | 49,156 | 1679.50 | 1.00296 | 2558.7 / 1978.4 | 136 | [通过](B2/confirmation_2/G/independent-verification.json) |
| B2 | 复核 2 | P | [12,288](B2/confirmation_2/P/checkpoint-12288.npz) | 49,156 | 1677.44 | 1.00155 | 2639.0 / 1750.7 | 188 | [通过](B2/confirmation_2/P/independent-verification.json) |

所有正式统计弃前 256 步。采样秒数是每组四条链在本地 CPU 上逐段累计的时间，独立复算耗时另列在收据中。 终端 NPZ 保存全部提议、接受、拒绝和保留样本。 正式批次公开全部中间 NPZ。独立复核批次公开每组完整终端 NPZ 和全部中间校验收据。 完整中间链在归档前通过逐段前缀检查。 [决策与分项门槛](decision.json) · [完整校验清单](SHA256SUMS)

## 独立批间复核和双向重加权

- D 的两批同目标复核共通过 76/76 项。 G 38/38，P 38/38。 [逐项结果](comparisons/D-confirmations.json)
- B2 的两批同目标复核共通过 76/76 项。 G 38/38，P 38/38。 [逐项结果](comparisons/B2-confirmations.json)
- G B1_confirmation_1 的 D→B 与 B→D 权重 Kish 比例为 0.99984 和 0.99986，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-G.json)
- G B1_confirmation_2 的 D→B 与 B→D 权重 Kish 比例为 0.99984 和 0.99986，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-G.json)
- G B2 的 D→B 与 B→D 权重 Kish 比例为 0.99984 和 0.99984，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-G.json)
- P B1_confirmation_1 的 D→B 与 B→D 权重 Kish 比例为 0.99932 和 0.99930，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-P.json)
- P B1_confirmation_2 的 D→B 与 B→D 权重 Kish 比例为 0.99932 和 0.99930，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-P.json)
- P B2 的 D→B 与 B→D 权重 Kish 比例为 0.99932 和 0.99930，同目标直接链端点吻合项分别为 38/38 和 38/38。 [逐项对照](comparisons/matched-P.json)

权重 Kish 比例反映权重退化程度。端点 MCSE 另在保留链的原有时间顺序上计算。同观测的 B 与 D 可以产生不同的后验。跨注入的独立增益、4,740 实维全带和 90 天采样由后续步骤验收。

原 LC5.9 正式采样和 P6.6.6 长链继续暂停。

## 复算

[采样器](../../../../scripts/research/route-b/run-tdcii-v193-step0601-d.py) · [独立转移复算](../../../../scripts/research/route-b/verify-tdcii-v193-step0601-d.py) · [同观测比较](../../../../scripts/research/route-b/run-tdcii-v193-step0601-comparisons.py) · [独立归档检查](../../../../scripts/research/route-b/verify-tdcii-v193-step0601-release.py)

在仓库根目录用 Python 3.11、NumPy 1.26.4 和 ArviZ 0.21.0 的项目环境执行。

~~~bash
export PYTHONPATH="src:scripts/research/route-b"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
edge=results/research/route-b/v193-step0601
(cd "$edge" && shasum -a 256 -c SHA256SUMS)
python3 -B scripts/research/route-b/verify-tdcii-v193-step0601-release.py --results "$edge" --manifest "$edge/SHA256SUMS" --compact
~~~
