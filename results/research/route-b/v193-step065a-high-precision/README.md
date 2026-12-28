# 06.5a · 重建源库高精度复核

本轮在测量前冻结了参考实现、19 个源行、两个观测日及原 \(10^{-10}\) 门槛。沿用重建 A/B 已存档的实际载荷。原始 SHA-256 拒绝及 52 个中心的准入状态保持原判。开发 B、两次确认流封存，原 LC5.9 和 P6.6.6 长链暂停。[高精度协议](../../../../configs/research/route-b/v193-step065a/high-precision-recheck.json) · [原始拒绝](../v193-step065a-numerical-repair/input-rejection.json) · [前轮重建审计](../v193-step065a-rebuilt-equivalence/README.md)

## 分带 00 的 19 个超限批次

逐批复核前轮登记的最差源，每个源覆盖两天。参考使用 70 和 100 位十进制精度，在两个冻结的轨道插值快照上逐链路计算有限臂响应，以复杂数 QR 拟合 16 个节点上的 7 个谐波，再用几何和求有限 Hann 窗投影。切换单个计算阶段时固定其余输入。在共同的高精度输出尺度上，四项最大相对差均位于源 41775012 的第二天。

| 差异来源 | 最大相对量 |
| --- | ---: |
| 有限臂响应的 FP64 算术 | \(1.36\times10^{-8}\) |
| 两套轨道与延迟输入的差 | \(2.90\times10^{-10}\) |
| 包络拟合算术 | \(2.24\times10^{-11}\) |
| 有限窗投影与实数坐标打包 | \(1.59\times10^{-10}\) |

70 和 100 位计算的最大相对差为 \(8.95\times10^{-64}\)。上述幅度是归因对照，随源和窗口而变。轨道插值快照仍是原二进制双精度，19 个源行的结果也只覆盖被登记的代表源。由此可定位近带边微弱保留泄漏中的主要误差，同时需要另行证明所有源的输入误差界。按原批次形状再次回放后，A 与 B 相对各自存档系数的最大误差分别为 \(6.35\times10^{-12}\) 和 \(3.99\times10^{-11}\)。这次回放的响应、几何、拟合和投影差异最大值依次为 \(1.37\times10^{-8}\)、\(2.90\times10^{-10}\)、\(2.04\times10^{-11}\) 和 \(1.16\times10^{-10}\)。结论与第一份收据一致。[逐源逐日结果](highprec-response.json) · [原批次形状对照](highprec-batched-response.json)

## 弱功率协方差坐标

对先前失败的 222 个坐标，以实际二进制浮点系数为输入，用公共二进制分母和整数加法精确求和 \((a_s^2+b_s^2)/2\)。三个分带的全部失败均重现。FP64 分带累加与精确和的最大相对差为 \(1.63\times10^{-15}\)。

| 分带 | 仍失败的坐标 | B 与历史对角量的最大相对差 |
| --- | ---: | ---: |
| 00 | 112/112 | \(1.67\times10^{-7}\) |
| 01 | 108/108 | \(2.45\times10^{-9}\) |
| 02 | 2/2 | \(1.00734\times10^{-10}\) |

二进制有理数精确地认证了所存系数的方差差异。认证范围止于所存输入，历史缺失系数、白化和四阶端点的绝对误差仍需单独证明。[弱坐标精确收据](weak-coordinate-exact.json)

## 四个中心及传播判定

对原四个中心的 96 个汇总端点，以 \(q+2c\) 的正尺度评估两条重建路径能否同时位于同一个 \(10^{-10}\) 参考范围。96 个汇总端点均未被这个必要条件排除。对四个中心的最不利对角和混合坐标，同一正值所需的最小公共容差用 \(|A-B|/(A+B)\) 检查。历史点值显示全部超限，需要把因子和算术误差纳入当前复核。通过汇总标量的必要检查仍不足以给出绝对前向上界。[96 项冻结收据复算](frozen-endpoint-necessary.json)


四个中心再次遍历每个库的 720 个批次、218,547 个源和四相位，独立检查了八个固定最不利坐标。八处点值的最小公共相对容差均高于 \(10^{-10}\)。在固定解码系数和存储三角因子的条件误差模型内，a-013 的对角索引 2387 所需的共同相对容差下界为 \(4.69\times10^{-9}\)，已超过门槛。另七处保守区间重叠，条件下界未确认超限。

96 个端点的全源正项范数传播给出较宽的条件上界。以各自的 \(q+2c\) 为尺度，系数差异项的最大上界为 \(2.46\times10^{-4}\)，白化差异项的最大上界约 5.01。这些是保守上界，不能作为实际偏差估计。两个分项均有 0/96 获得原预算证明。轨道与响应输入、协方差构造及候选归约的端到端绝对界仍不完整。[a-010](white-a-010.json) · [a-012](white-a-012.json) · [a-013](white-a-013.json) · [a-040](white-a-040.json) · [验收裁决](decision.json)

本轮只处理开发 A 的原四个中心。用 \((r+e)^4-r^4\) 控制单相位秩一四阶扰动，通过全源加权和、白化围栏及候选 \(q+2c\) 尺度传播。误差预算仍为输入 \(4\times10^{-11}\)、协方差和白化 \(2\times10^{-11}\)、算术 \(4\times10^{-11}\)。历史源库的字节缺口保持记录。没有足够的绝对误差上界时，正式 52 中心及逐轴校准和扩秩均继续暂停。

## 复跑

在仓库根目录使用原 Triangle-GB Python 3.11 环境，另需 `mpmath`。保持单线程 BLAS。以下 `A`、`B` 对应持久诊断源库 `data/processed/tdcii/v193-065a-rebuilt-reference/path-a` 和 `path-b`。`OUT` 需为已有的空输出目录。

```bash
S=scripts/research/route-b
PLAN=configs/research/route-b/v193-step065a/high-precision-recheck.json
export PYTHONPATH="src:$S:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python "$S/audit-tdcii-v193-step065a-highprec-batched-response.py" \
  --protocol "$PLAN" --left "$A" --right "$B" --out "$OUT/highprec-batched-response.json"
python "$S/verify-tdcii-v193-step065a-weak-coordinate-exact.py" \
  --protocol "$PLAN" --path-a "$A" --path-b "$B" --out "$OUT/weak-coordinate-exact.json"
python "$S/verify-tdcii-v193-step065a-frozen-endpoint-receipts.py" \
  --out "$OUT/frozen-endpoint-necessary.json"
for ordinal in 10 12 13 40; do
  center=$(printf 'a-%03d' "$ordinal")
  python "$S/replay-tdcii-v193-step065a-highprec-endpoints.py" \
    --source "$A" --reference "$B" --ordinal "$ordinal" --out "$OUT/white-$center.json"
done
python "$S/summarize-tdcii-v193-step065a-highprec.py" \
  --directory "$OUT" --out "$OUT/decision.json"
```
