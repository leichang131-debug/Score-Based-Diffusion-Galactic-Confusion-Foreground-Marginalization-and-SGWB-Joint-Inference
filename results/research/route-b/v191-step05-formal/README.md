# v1.9.1 · 第 05 项 G/P 正式首预算

**正式首预算已完成，暂不具备启用两次独立确认流的条件。** G 组未通过 秩 Rhat、bulk ESS、tail ESS，延长门槛未通过 bulk ESS、tail ESS。 P 组未通过 秩 Rhat、bulk ESS、tail ESS，延长门槛未通过 秩 Rhat、bulk ESS、tail ESS。两次确认流尚未启用。LC5.9 正式采样与原 P6.6.6 长链继续暂停。[冻结协议](../../../../configs/research/route-b/protocol-05-formal.md) · [独立复算](independent-verification.json) · [裁决](decision.json)

本轮沿用已验收的 G/P 短链观测、十参数先验和联合提议，在两天等臂 XYZ2 的 60 实维投影上运行。使用种子 2612692931 的归一化目标。每组四链，每链 12,288 步，弃去前 256 步，每链保留 12,032 步。

| 组 | 首预算 | 最大秩 Rhat | 最小 bulk ESS | 最小 tail ESS | 最小区域 ESS | 最大区域 MCSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| G | 未通过 | 1.0499 | 67.8 | 37.8 | 3781.5 | 0.00661 |
| P | 未通过 | 1.0747 | 48.4 | 26.8 | 5684.9 | 0.00527 |

| 组 | −2.95 跨越，链 1–4 | −2.8 跨越，链 1–4 | −2.5 跨越，链 1–4 |
| --- | --- | --- | --- |
| G | 176 / 128 / 120 / 172 | 548 / 524 / 528 / 594 | 1204 / 1118 / 1226 / 1356 |
| P | 218 / 210 / 230 / 236 | 662 / 746 / 676 / 774 | 1171 / 1448 / 1364 / 1382 |

P 第 1 链前半段全局接受为 669/2145，后半段为 **446/2164**。该链保留段最长连续 2,559 步没有全局接受，期间仍可发生局部更新。P 第 4 链峰频 5% 和 95% 分位 ESS 分别为 2055.85 与 3294.97，其最小十参数尾部 ESS 为 108.64（`log_Omega_ast`）。前后半段最小尾部 ESS 分别为 36.12 与 26.82。[采样轨迹与 P 组诊断](formal-traces.png)

| 组 | 完整似然调用 | 累计采样墙钟秒 | 登记到末次收据秒 | 峰值 RSS GiB | 最小 bulk / tail ESS 每采样小时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| G | 49,156 | 584.3 | 585.0 | 0.353 | 417.6 / 233.1 |
| P | 49,155 | 584.3 | 585.1 | 0.353 | 298.0 / 165.4 |

两组在本机 CPU 并行运行。独立程序重放 98,304 次 MH 更新，逐一核对累计检查点、更新分支、Hastings 比率和随机状态。Hastings 比率最大差为 8.17e-13 nat，固定目标哨点最大差为 4.55e-13 nat。独立复算用时 12.5 秒。[耗时与资源](timing.json)

## 复算

从仓库根目录使用已验证的 Triangle 运行环境与 ArviZ 0.21.0。G/P 的 `checkpoint-12288.npz` 含完整链，其余文件为可恢复的累计前缀。

```sh
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd results/research/route-b/v191-step05-formal && shasum -a 256 -c SHA256SUMS)
python -B scripts/research/route-b/verify-tdcii-item05-formal.py --out results/research/route-b/v191-step05-formal --config configs/research/route-b/tdcii-v191-step05-formal.json
```

本轮验收范围为当前冻结 B 目标的采样质量。与强高斯参考的后验增益、覆盖率及全频带迁移仍需单独实验。
