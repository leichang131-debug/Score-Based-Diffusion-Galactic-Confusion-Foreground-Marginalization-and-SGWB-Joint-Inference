# v1.9.1 · 第 05 项新目标短链与断点恢复

**通过，可登记新目标正式采样。** 两组均达到登记的短链门槛。新正式及复验流未启用。LC5.9 正式采样、原 P6.6.6 长链继续暂停。[冻结协议](../../../../configs/research/route-b/protocol-05.md) · [独立复算](independent-verification.json) · [准入裁决](decision.json)

固定两天等臂 60 实维、十参数原先验，以及第 04 项真值锚点的同一对 G/P 观测。主目标使用种子 `2612692931` 的归一化密度。联合 Student-t 提议使用独立开发拟合流，两组提议和正式短链独立流均在执行前冻结。每组四链、每链 1,024 步，弃前 128 步。独立复算重放 8,192 次 MH 更新，核对各分支 Hastings 比率及完整随机状态。由第 137 步恢复后，除墙钟外全部字段与连续运行一致。

| 组别 | 短链裁决 | 局部 / 全局接受率 | −2.95 跨越，链 1 至 4 | −2.8 跨越，链 1 至 4 | −2.5 跨越，链 1 至 4 |
| --- | --- | --- | --- | --- | --- |
| G | 通过 | 0.5666 / 0.2865 | 8 / 16 / 6 / 12 | 32 / 44 / 38 / 52 | 60 / 109 / 78 / 115 |
| P | 通过 | 0.5598 / 0.3357 | 18 / 14 / 14 / 20 | 48 / 60 / 46 / 50 | 80 / 112 / 94 / 99 |

P 第 4 链的前半段全局接受 **59/162**，后半段 **58/158**。最长相同状态段为 18 步。该链峰频 5% 和 95% 分位 ESS 分别为 133.302 和 260.601。全保留段十参数最小尾部 ESS 为 21.073，前后两半最小值分别为 16.371、5.898。[薄弱区域往返与滞留](weak-regions.json) · [峰频轨迹及第 4 链全局接受](short-traces.png)

P 第 1 链后半段全局接受只有 2/153，达到至少一次的短链门槛。P 组最大秩 Rhat 为 1.2459，最小 bulk ESS 为 11.91，最小 tail ESS 为 13.74（`delta_x_amp`）。G 组三条分界的最小逐链跨越次数为 6 / 32 / 60。短链诊断用于识别需在正式预算复查的几何困难。正式链门槛为三处分界每链至少 8 次、区域 ESS ≥200、MCSE ≤0.05、十参数秩 Rhat ≤1.01、bulk ESS ≥400、tail ESS ≥200。

主链共 8,200 次完整似然调用。G/P 的连续路径耗时分别为 46.97 和 46.97 秒。两组并行执行，时间采用各自墙钟。独立复算的 Hastings 比率与目标探针最大误差分别为 5.72e-13 和 4.55e-13 nat。完整重放、逐链接受和十参数诊断见独立复算收据。

## 复算

从仓库根目录使用 Triangle 数值环境。诊断固定 ArviZ 0.21.0。先核对 [SHA-256 清单](SHA256SUMS)，再对本目录完整短链重放。

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B scripts/research/route-b/tdcii_item05_audit.py --out results/research/route-b/v191-step05-short --config configs/research/route-b/tdcii-v191-step05.json
```
