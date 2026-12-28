# TDC II 06.5a · 重建源库数值等价性

本协议只覆盖已登记的开发 A。原始源库仍因 114 个系数批次和四个协方差分带缺失而未通过 SHA-256 准入。两条重建路径和验收尺度在打开新对照前登记。路径 B 的代码摘要及输入绑定在生成和比较前分别归档。开发 B 和两次确认流封存，原 LC5.9 正式采样与 P6.6.6 长链暂停。[冻结协议](../../../../configs/research/route-b/v193-step065a/rebuilt-equivalence.json) · [原始源库拒绝记录](../v193-step065a-numerical-repair/input-rejection.json)

## 重建路径和误差预算

- A 保留 606 个原 SHA-256 通过的批次，114 个缺失批次来自登记的原 06.3 Triangle 重建。三个原协方差分带沿用完整指纹，缺失的四个按最终系数重算。
- B 采用独立等臂逐段延迟的有限臂响应、复 QR 包络拟合和以频点单位计算的中心化 sinc Hann 投影。保持 218,547 个源、原 TCB 历元、相位零点及 FFT 支撑。生成阶段仅读取冻结输入，114 个批次的输出指纹先封存。另以原有限采样时窗的直算 FFT 校验四个固定源行/批/日。[生成前登记](path-b-producer-registration.json) · [B 的 114 批产物指纹](path-b-coefficient-rebuild.json)
- 正项门槛继续用 \(10^{-10}\)。在四阶端点尺度下，为原始系数、协方差和白化、浮点累加分别预留 \(4\times10^{-11}\)、\(2\times10^{-11}\)、\(4\times10^{-11}\)。端点 \(q-2c\) 使用 \(q+2|c|\) 的正尺度。跨零的截断区间需走全源精确收缩；浮点保护区间仍跨零时保持未决。点估计吻合只能作为误差分析的证据，签发准入还需要能证明的前向误差上界。

## 源系数与协方差结果

| 检查 | 结果 |
| --- | --- |
| 114 个缺失系数批次，57,251 个源 | 19/114 个批次逐源门槛失败，均位于分带 00 |
| 逐源正余弦联合相对差 | 最大 \(1.0067\times10^{-8}\)，参考为 B |
| 整批 Frobenius 相对差 | 最大 \(7.70\times10^{-12}\) |
| 七个分带的独立 Gram 和历史锚点 | A 7/7，B 4/7 |
| A/B 七个完整分带的 Frobenius 相对差 | 最大 \(1.24\times10^{-13}\) |
| B 相对历史分带对角的逐坐标验收 | 分带 00、01、02 共 222 个坐标超限，最大 \(1.67\times10^{-7}\) |

路径 A 的同实现复跑只作为重现性对照。19 个失败批次的最差源位于首个保留频点下方。以最差源的第二天为例，有限响应包络节点的相对差为 \(6.53\times10^{-13}\)。固定拟合与投影后，替换响应包络使输出差达到 \(1.25\times10^{-8}\)。固定包络、只改变拟合求解器的输出差为 \(2.19\times10^{-11}\)。分带验证同时核对独立 Gram 累加、06.2 归档的固定矩阵作用、全部对角及 60 维投影。弱能量坐标的超限如实保留。[逐源差](independent-coefficients.json) · [归因](response-fit-attribution.json) · [分带 A](covariance-bands-a.json) · [分带 B](covariance-bands-b.json) · [两路径和原件锚点](covariance-bands-pair-diagnostics.json)

06.3 的历史稠密锚点也已回放。两套路径共 168 个参数节点与窗口组合通过，逐组合均使用原 66 条固定观测。密度最大绝对差为 \(3.26\times10^{-8}\) nat，二次型最大相对差为 \(9.15\times10^{-12}\)。稠密锚点通过未解除逐源和弱坐标失败。[6 节点 × 14 窗口复算](dense-anchors.json)

## 四个控制中心

控制点仅复用原开发 A 的固定 G/P 实现及 24 条已登记方向。计算包括各自稠密 D、两套白化、218,547 个源的四阶双迹、全部 4,740 个对角和 11,231,430 个混合项，以及双种子的六个候选。历史 4,740 维对角与混合项只有区间，按相容性核对。两条路径在逐源和分带上已触发失败，控制点收据均为诊断。四个控制中心均完整遍历两套库的全源及全坐标。相对原归档的最大双迹差为 \(8.18\times10^{-11}\)，A/B 双迹最大相对差为 \(4.96\times10^{-11}\)，候选 \(q,c\) 的最大 A/B 相对差为 \(7.08\times10^{-11}\)。96 个候选端点的新旧区间均相容。独立全源计算仍发现四个中心逐坐标超限，最大对角差 \(3.53\times10^{-8}\)，最大混合差 \(1.91\times10^{-7}\)。固定观测的 A/B 似然最大绝对差 \(3.15\times10^{-8}\) nat。双实现的点值差无法给出冻结预算要求的前向误差上界。四个中心的正式准入为 0/4。[a-010](canary-a-010.json) · [a-012](canary-a-012.json) · [a-013](canary-a-013.json) · [a-040](canary-a-040.json) · [裁决](decision.json)

将归档原 SHA-256 失配收据继续保留。独立界限未获支持，正式 52 中心复算、逐轴权重校准、扩秩和 06.5b 继续等待准入。原 52 个开发 A 中心的结论仍有效。

后续的[高精度复核](../v193-step065a-high-precision/README.md)完成了 19 个登记源行的响应误差归因、222 个弱功率坐标的精确求和和四个中心的条件传播。原 \(10^{-10}\) 门槛下仍无正式准入。

## 复跑

在仓库根目录启用登记的 Triangle-GB Python 3.11 环境及已有数值依赖，设置 `PYTHONPATH` 含 `src`、`scripts/research/route-b`、`scripts/research/route-a`、`external/triangle-simulator`，将 BLAS 与 OMP 固定为单线程。脚本的 `--help` 显示输入和输出参数。

1. 用 `prepare-tdcii-v193-step065a-rebuilt-bank.py` 将原始匹配文件与登记的 A 产物合成路径 A。运行 `rebuild-tdcii-v193-step065a-path-b.py` 并用同一个准备脚本的 `--override`、`--producer-manifest` 模式合成 B。
2. 运行 `verify-tdcii-v193-step065a-rebuilt-coefficients.py` 和 `verify-tdcii-v193-step065a-rebuilt-covariances.py`。对 A/B 分别生成分带收据，再作双库比较。`assemble-tdcii-v193-step065a-rebuilt-reference.py` 认证组合清单，并允许显式标记诊断用途的四个中心。
3. 用 `verify-tdcii-v193-step065a-rebuilt-dense-anchors.py` 和 `verify-tdcii-v193-step065a-rebuild-canary.py` 复跑历史锚点和控制中心，最后调用 `summarize-tdcii-v193-step065a-rebuilt-equivalence.py`。本轮的两套诊断源库存于本机 `data/processed/tdcii/v193-065a-rebuilt-reference/`，本目录仅提交清单、代码和数值收据。
