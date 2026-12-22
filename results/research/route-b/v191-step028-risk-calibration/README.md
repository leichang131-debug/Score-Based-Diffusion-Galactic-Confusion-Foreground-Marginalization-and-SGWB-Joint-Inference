# 02.8 物理风险校准 · 开发 A

**开发 A 提名 512 个中心 × 每中心 32 对、普通百分位风险上界。**同矩混合设计为 64 个中心。下一轮应先登记该唯一设计，再用独立开发 B 检查。正式 02.9 样本量仍未签发。[开发 B 提名收据](development-b-nomination.json) 第 03 项保留流继续封存，LC5.9 正式采样和原 P6.6.6 长链维持暂停。该试验针对两天等臂时域、每日五点、60 实维，使用原稠密高斯 D 和两个冻结的 B 种子。[冻结协议](../../../../configs/research/route-b/tdcii-v191-step028-risk-calibration.json) · [运行登记](registration.json)

## 物理先导和第 45 个中心复核

256 个独立广域中心各 64 对 G/P，另有旧第 45 个中心处 256 对新 G/P、16 个新邻域中心各 128 对。所有对均共享各自的 ACC、OMS 和 SGWB 实现，逐源 P 相位和匹配高斯 G 系数独立。专题面板单列；比较规模只使用广域数据。上批两套权重、源目录、坐标和十参数域继续使用。配对风险先对两种子取等权平均，外层按中心等权。

| 队列 | 中心数 | 每中心 G/P 对数 | ACC–AST 均值 | 最小中心均值 | 最大中心均值 | 最大单对风险 | 至少 +1 的实现数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧档第 45 个广域中心 | 1 | 16 | 0.11547 | 0.11547 | 0.11547 | 1.7343 | 1 |
| 同一参数点的新观测 | 1 | 256 | -0.01848 | -0.01848 | -0.01848 | 0.80616 | 0 |
| 邻域新中心 | 16 | 128 | 0.0043978 | -0.055845 | 0.059929 | 1.3963 | 17 |
| 新广域先导 | 256 | 64 | -0.00099078 | -0.11896 | 0.036335 | 1.8007 | 5 |

同一参数点的四个独立 64 对区块均值为 -0.002879, -0.026600, -0.024807, -0.019635。新广域中心均值的偏度为 -6.4345，最大中心方差贡献比例为 0.41707，两半均值的样本协方差为 5.1837e-05。中心内波动、中心间差异和极端实现逐项归档。完整登记分母均参与统计。[专项诊断](acc-ast-diagnostic.json) · [同点和邻域数值收据](special-receipt.json) · [物理收据](physical-receipt.json)

## 候选设计比较

每个候选以 2,048 次外层模拟和每次 16,000 次整中心联合重采样核对原四项、扩展八项和物理风险族。四个零假设包含中心化物理分布、稀有中心、稀有实现和组合尾部。备择有原效应和向界限收缩一半的较弱效应。风险族内部仍用 \(0.05/24\)；20 套设计的 280 条蒙特卡洛声明各分配 \(0.05/280\)，置信界按单侧 Clopper–Pearson 计算。表中最大上界跨该列注明的全部零假设，最小功效下界取两种备择。阈值分别为 5% 和 80%。

| 中心数 N | 对数 R | 风险区间 | 中心化风险族上界 | 四情景风险族最大上界 | 全部族最大上界 | 最小联合功效下界 | 设计 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 64 | 32 | 普通百分位 | 2.21% | 24.10% | 24.10% | 52.98% | 未通过 |
| 64 | 32 | Bootstrap-t | 2.41% | 24.51% | 24.51% | 52.98% | 未通过 |
| 64 | 64 | 普通百分位 | 2.41% | 32.14% | 32.14% | 52.98% | 未通过 |
| 64 | 64 | Bootstrap-t | 2.47% | 32.74% | 32.74% | 52.98% | 未通过 |
| 128 | 32 | 普通百分位 | 1.81% | 14.82% | 14.82% | 90.13% | 未通过 |
| 128 | 32 | Bootstrap-t | 1.74% | 15.45% | 15.45% | 90.13% | 未通过 |
| 128 | 64 | 普通百分位 | 2.14% | 17.09% | 17.09% | 90.13% | 未通过 |
| 128 | 64 | Bootstrap-t | 2.21% | 17.14% | 17.14% | 90.13% | 未通过 |
| 256 | 32 | 普通百分位 | 1.67% | 6.07% | 6.07% | 99.17% | 未通过 |
| 256 | 32 | Bootstrap-t | 1.74% | 7.15% | 7.15% | 99.17% | 未通过 |
| 256 | 64 | 普通百分位 | 1.53% | 5.61% | 5.61% | 99.17% | 未通过 |
| 256 | 64 | Bootstrap-t | 1.67% | 6.92% | 6.92% | 99.17% | 未通过 |
| 512 | 32 | 普通百分位 | 1.31% | 2.66% | 2.92% | 99.58% | 通过 |
| 512 | 32 | Bootstrap-t | 1.38% | 2.92% | 2.92% | 99.58% | 通过 |
| 512 | 64 | 普通百分位 | 1.94% | 3.10% | 3.10% | 99.58% | 通过 |
| 512 | 64 | Bootstrap-t | 1.94% | 2.79% | 2.92% | 99.58% | 通过 |
| 1024 | 32 | 普通百分位 | 1.53% | 2.34% | 2.34% | 99.58% | 通过 |
| 1024 | 32 | Bootstrap-t | 1.74% | 2.28% | 2.28% | 99.58% | 通过 |
| 1024 | 64 | 普通百分位 | 1.45% | 2.60% | 2.60% | 99.58% | 通过 |
| 1024 | 64 | Bootstrap-t | 1.53% | 1.94% | 2.21% | 99.58% | 通过 |

N>256 为基于广域开发池的经验外推。同矩已知混合的功效计算沿用冻结的旧开发混合池。开发 B 需以新物理和新混合数据复核所提名设计。所有试验的布尔事件、共享重采样索引摘要、完整矩和观测级风险已归档。[设计比较](design.json) · [独立验收](independent-verification.json) · [阶段裁决](decision.json)

各阶段记录累计 12.05 分钟，峰值 RSS 3.67 GiB。区间方法的失败行、风险尾部和特殊实现均保留。

## 复算

从仓库根目录执行。复算需要已登记的 Triangle、源响应缓存、Python 和科学计算依赖。生成端以整中心校验并可在同一协议、代码及输出目录下恢复。状态编排仅能启用开发 A。使用新目录可完整重放。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tdcii_python=environments/triangle-gb/.venv/bin/python
tdcii_script=scripts/research/route-b
tdcii_out=results/research/route-b/v191-step028-risk-calibration
(cd "$tdcii_out" && shasum -a 256 -c SHA256SUMS)
"$tdcii_python" -B "$tdcii_script/verify-tdcii-risk-development.py" --verify-dir "$tdcii_out"
tdcii_scratch=$(mktemp -d)
export MPLCONFIGDIR="$tdcii_scratch/mpl"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-development.py" generate --out "$tdcii_scratch/A"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-development.py" compare --out "$tdcii_scratch/A"
"$tdcii_python" -B "$tdcii_script/verify-tdcii-risk-development.py" --verify-dir "$tdcii_scratch/A" --write-receipt "$tdcii_scratch/A/independent-verification.json"
"$tdcii_python" -B "$tdcii_script/run-tdcii-risk-development.py" decide --out "$tdcii_scratch/A"
```
