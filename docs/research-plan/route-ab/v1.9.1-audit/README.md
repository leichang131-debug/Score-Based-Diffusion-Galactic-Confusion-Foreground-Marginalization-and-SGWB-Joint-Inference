# 路线 A/B v1.9.1 的高阶物理复算

[技术方案](../route-ab-implementation-plan-v1.9.1.pdf) · [证据与执行索引](../v1.9.1-evidence.md) · [逐项摘要](summary.json) · [本次重放记录](replay.json) · [文件摘要](SHA256SUMS)

输入固定于 [97d3937](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/97d3937425e3a1ed2ef999eb092c2564a714aac9)。本目录仅复算原第 02 项及此前记录。已见的 12 个开发中心和 64 个历史评估中心不再提供新模型的独立证据。第 03 项及后续确认保留流未使用。未训练、未续链、未生成新确认样本。

## 从仓库复核

在仓库根目录使用 Python 3.11 和 NumPy。第一条校验本包文件完整性，第二条从仓库上游收据和表格推导统计量，运行时无需外置目录。请保持断言启用。

~~~sh
audit=docs/research-plan/route-ab/v1.9.1-audit
(cd "$audit" && shasum -a 256 -c SHA256SUMS)
python3 -B "$audit/verify.py"
~~~

[verify.py](verify.py) 检查原登记配置、执行器、24 个固定输入及两个数组包，重建两套权重、16,000 次中心重采样和 P 第 4 链统计。它独立枚举八个振幅的有效集合，检查最优性条件，按中心留出重新估计两种八轴振幅。它还用解析导数核对 11 条方向的高斯方差与旋转模型响应。它会检查逐源结果的数值范围与恒等式。重建物理标签本身需执行下节。可选参数 `--write-summary` 仅供有意重新生成摘要的维护操作，更新后应重新核对文件摘要。

## 在独立目录重建物理标签

使用仓库 Triangle 环境并保留其原始 TDC II 目录、轨道、筛选与有限窗缓存。本轮用 CPython 3.11.14、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.11.2，绘图字体 Hiragino Sans GB。运行前检查内存、显存和磁盘。脚本按单线程 CPU 重放，无需 CUDA。若解释器随目录移动失效，可用同平台 Python 3.11 并在 PYTHONPATH 追加该环境的 site-packages。

~~~sh
audit=docs/research-plan/route-ab/v1.9.1-audit
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=environments/triangle-gb/.venv/bin/python
scratch=$(mktemp -d)
"$py" -B "$audit/replay.py" "$scratch/replay"
"$py" -B "$audit/verify.py" --data-dir "$scratch/replay"
~~~

[replay.py](replay.py) 只向仓库外的新路径写入结果。它复制下列脚本依次执行，最后调用独立验证器。单独直接执行各计算脚本会在脚本所在目录写结果。复算文件中 CSV 的换行统一为 LF。重放记录逐文件给出 SHA-256 与字节比较结果。数值对照要求非得分表相对差不超过 $10^{-8}$，得分表主要列相对差不超过 $5\times10^{-5}$，步长敏感性差的绝对值不超过 $5\times10^{-6}$。逐源积分的两项绝对残差分别须小于 $10^{-12}$，三条登记方向的方差改变量相对残差须小于 $10^{-7}$。浮点残差和图像哈希依赖计算库与字体。重放耗时为本机墙钟，包含导入与读入。

| 代码 | 产物 | 解释 |
| --- | --- | --- |
| [audit_archive.py](audit_archive.py) | [archive.json](archive.json) | 历史双种子、物理能量、固定与重选轴、低 ACC 与 P 第 4 链回放。轴号从 1 开始。 |
| [audit_dev.py](audit_dev.py) | [loo.csv](loo.csv) · [own_axes.csv](own_axes.csv) · [score_variances.csv](score_variances.csv) | 每折用其他 11 个中心选轴。旋转后在固定切片上做非负最小二乘。每折八轴与 11 个参数方向。 |
| [verify_phases.py](verify_phases.py) | [quadrature.json](quadrature.json) | 另一条源响应计算路径，用四组正反相位覆盖八等分节点。两条路径共享 Triangle、目录和窗约定。 |
| [tensor.py](tensor.py) · [check_tensor.py](check_tensor.py) | [tensor.csv](tensor.csv) · [tensor_unit.json](tensor_unit.json) | 比较张量范数差，五维七源显式核对符号和系数。尚未运行 60 维完整显式密度。 |
| [fold_projections.py](fold_projections.py) 调用 [fit_contracted.py](fit_contracted.py) | [fold_projections.csv](fold_projections.csv) · [fit_contracted.csv](fit_contracted.csv) | 每折 12 行，八列为各轴真实四阶强度。先排除 center 等于 held_out 的行再求均值，最后用留出行评价。 |
| [figure.py](figure.py) · [contrast.py](contrast.py) | [逐折图](rotation.png) · [振幅对照](targets.png) | 中心等权，先平均平方误差再开方。横轴按高斯误差归一，低于 1 有利。 |

## 复核时容易混淆的量

- [原 02 收据](../../../../results/research/route-b/v19-step02/verification.json)的开发旋转对照使用全部 12 中心的逐源投影均值。这里的 `rotated` 表示另一种固定切片拟合，`contracted` 表示逐一留出的逐源投影拟合。新方法均为开发诊断。
- `relative_reduction_physical` 为同一高斯参数得分在物理模型下相对方差降幅，乘 100 后为百分数。投影去除两仪器和四银河切向，不消去其他 SGWB 方向。该量不度量后验增益。
- `matched4_ratio6` 假设每轴四阶恰好匹配，区别于实际拟合的六阶值。96 条轴记录来自 12 个中心。轴、频点、训练种子均不充当独立重复。
- 单个正交基的张量误差差等于秩乘自选轴 MSE 差。多基应使用完整 Gram 交叉项。两套统计不能重复计票。
- [statistics.json](statistics.json) 与 [v1.9 原表](../v1.9-statistics.json) 字节一致。[baseline-checks.txt](baseline-checks.txt) 是前次 v1.9 复核记录，包含 56 项输入及本机 40 个旧分块。其[历史命令](../v1.9-audit/README.md)与本版逐源重放分别记录。
