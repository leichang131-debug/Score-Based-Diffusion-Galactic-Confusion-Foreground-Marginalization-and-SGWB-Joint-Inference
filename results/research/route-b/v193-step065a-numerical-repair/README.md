# TDC II 06.5a · 全带四阶数值复验

**正式数值复验阻塞在源库指纹校验。逐轴权重校准、扩秩和 06.5b 尚未获准。** 06.5a 开发 A 的裁决仍有效。复验锁定原 52 个中心、两天等臂稠密 D、原 4,740 维白化坐标，以及 E_group、B、同结构去 DSM 三组双种子权重。原门槛为 \(10^{-10}\)。[冻结协议](../../../../configs/research/route-b/v193-step065a/numerical-repair.json) · [原始裁决](../v193-step065a/decision.json) · [本轮裁决](decision.json)

## 输入复核

两次原流程重建均恢复 218,547 个源的 ID、统一历元、频点和分带。逐文件核验了重建清单与本机实际字节。两次各有 125/720 个源系数批次和 5/7 个协方差分带的 SHA-256 与历史归档不一致。两套重建的逐源余弦与正弦联合相对差最大为 \(7.08\times10^{-12}\)，分带协方差最大相对 Frobenius 差为 \(1.99\times10^{-14}\)。改变 BLAS 核函数或线程数后也无法恢复完整的归档指纹。两套重建的比较无法量化各自与历史源文件的逐值差。正式执行器在生成收据前拒绝这些输入。[重建桥接及逐批指纹](rebuilt-pair-bridge.json) · [独立预检](independent-verification.json) · [输入拒绝收据](input-rejection.json)

原 52 个中心按归档清单逐个核对。逐层枚举每组四中心的 \(4^4\) 个有序重抽，原四项和扩展八项同时上界的最大复算差为 \(2.95\times10^{-17}\)。这项复核使用历史收据的数值。原先全带 \(0/13\) 分层裁决及 \(99.9\%\) 尾部样本量证据继续有效。

## 实现和校验范围

主实现对稀疏源系数应用均衡化 Cholesky 三角因子，使用解析相位矩积累全源双迹和坐标收缩。独立实现采用直接三角求解与四相位的非负 Gram 累加，在严格上三角逐项复算。比较六个候选的平方误差差 \(q-2c\) 时，按各自的正项 \(q,c\) 及实现差确定误差界。保留 1,024 和 4,096 个相位原子的包络，以剩余相位的质量、最大白化平方范数和协方差对角限幅。含零的区间触发全源精确收缩。精确误差界仍含零时维持未决。独立收缩涵盖 4,740 个对角项和 11,231,430 个 \(i<j\) 项。

直接实现、独立坐标收缩和 90 位多精度校验通过确定性已知答案。小规模全张量对照的最大绝对差为 \(2.71\times10^{-20}\)。零端点触发回退并保留为未决，已验证。[直接收缩](known-answer-direct.json) · [逐坐标验算](known-answer-coordinate-sheet.json) · [多精度验算](known-answer-multiprecision.json)

**正式收据为 0/52。** 使用重建源库的全带诊断收据标记为仅供诊断。恢复与原 SHA-256 一致的源系数与分带矩阵后，才能在冻结的 52 个中心补齐正式收据。逐轴权重校准和扩秩等本项通过后再评估。各保留流封存，原 LC5.9 正式采样和 P6.6.6 长链继续暂停。


四个诊断中心为 `a-010`、`a-012`、`a-013`、`a-040`，覆盖原混合区间跨零、低 ACC 双迹低估以及原方法舍入差最大的中心。每点复算全部 218,547 个源。双迹与历史值的最大相对差为 \(6.57\times10^{-11}\)，与显式四相位公式和全部坐标双迹的相对差分别不超过 \(3.5\times10^{-16}\) 和 \(5.1\times10^{-15}\)。最弱项依旧可能表现出模型失配。`a-010` 两个 B 种子的混合平方误差差分别为 \(+0.02124\) 和 \(+0.02687\)。低 ACC 中心 `a-013` 双迹为 148.298811660。诊断数据来自重建源库，保留单独的输入指纹。[跨零中心](diagnostic-a-010.json) · [低 ACC 对照一](diagnostic-a-012.json) · [低 ACC 对照二](diagnostic-a-013.json) · [原最大舍入差](diagnostic-a-040.json)


在两个中心额外完成主实现与独立显式坐标收缩。\(q,c\) 正项最大相对差为 \(1.08\times10^{-13}\)，双迹最大相对差为 \(5.42\times10^{-13}\)。原混合包络跨零的 a-010 经收紧后，两个 B 种子的区间分别为 \([0.01679,0.02155]\) 和 \([0.02194,0.02721]\)。并行全源精确收缩分别给出 \(0.02124\) 和 \(0.02687\)。两中心共 12 个混合端点的收紧区间均未跨零，含零时的精确回退由已知答案覆盖。[a-010 两实现验算](contraction-diagnostic-a-010.json) · [a-040 两实现验算](contraction-diagnostic-a-040.json)

本轮恢复结果、缺失文件及 A800 握手状态见[原始源库恢复记录](source-recovery/README.md)。

另行冻结并完成的[重建源库数值等价性检查](../v193-step065a-rebuilt-equivalence/README.md)已复验全部缺失批次、七个分带和四个控制中心。原始 SHA-256 裁决保留，重建路径尚未取得启动 52 个中心的资格。

## 复现

在仓库根目录启用现有 Triangle-GB 的 Python 3.11 环境及 NumPy/SciPy。`SOURCE` 指源库目录，`OUT` 指已有的输出目录。

```bash
S=scripts/research/route-b
export PYTHONPATH="src:$S:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python "$S/verify_tdcii_065a_numerical_repair.py" \
  --regenerated-source-bank "$SOURCE" --authenticate-generated-bytes \
  --out "$OUT/preflight.json"
python "$S/run-tdcii-v193-step065a-numerics.py" \
  --source-bank "$SOURCE" --out "$OUT/strict"
python "$S/verify_tdcii_065a_numerical_repair.py" \
  --repair-receipt-dir "$OUT/strict" --out "$OUT/independent-replay.json"
```

两套重建源库可用 `verify_tdcii_065a_source_bridge.py --left … --right … --out …` 比较。使用 `diagnose-tdcii-v193-step065a-numerics.py --source … --ordinal … --coordinates --out …` 复现全带诊断。四个初始诊断的执行版本单独归档以复核代码指纹。[原执行版本](diagnostic-initial.py)

已知答案脚本为 `test-tdcii-v193-step065a-{direct,coordinate-sheet,multiprecision}.py`，多精度校验另用 `mpmath`。
