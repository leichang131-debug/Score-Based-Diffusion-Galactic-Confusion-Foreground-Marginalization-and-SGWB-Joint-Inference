# v1.9.5 C6.1 两天全带缓存开发复验

[冻结协议](../../../../configs/research/route-b/v195-c6-1/protocol.json) · [v1.9.5 方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.5.pdf) · [旧源库失败记录](../v193-step065a-numerical-repair/input-rejection.json)

## 输入与执行范围

- 复用 06.2 中已经披露的一对两天等臂 XYZ2 G/P，完整保留每日 395 点和 4,740 实坐标。两套条件头为 06.4 原权重。输入包括参数原始行、7 个舍入 Gram 文件、源库清单、ID、原冻结 Hann 窗因子、观测约定和代码指纹。没有模拟新物理观测。
- 数值对照采用同一个重建舍入 Gram 源库与同一原始白化坐标。参数点 0、21、25、28 另与 06.2 既有密度比对，历史七带仅三带逐字节匹配。跨库差异单列为敏感性检查，不能解释成纯缓存误差或历史源库等价性证明。
- 分量缓存分别以 AST 指数和声波峰频为键。振幅变化时用同一分量精确缩放。合并缓存以两个形状和两个振幅的 FP64 字节为键。两路在 `commit` 时才交换缓存和状态，`rollback` 时继续使用原已接受缓存。因子、白化和模型头在每个试验点重算。
- 同一物理观测的 G/P 右端共用同一因子，同时对照分开计算。协方差可独立用带主元的 LU 复核标量。复核器用补偿求和重算二次型、XYZ 雅可比和两套 B 的归一化混合密度比。冻结 Hann 仅做标量高斯对照，学习头仍采用原始坐标。
- 连续和新进程恢复分别执行。第 5 个预定开发动作后存检查点，恢复时验证域、输入、模型、环境、缓存键和已接受状态，再从空缓存重建。此项是缓存事务恢复。第 137 步 MCMC 恢复属于后续采样验收。

## 已测预定开发动作

连续测量在本机 macOS ARM64 单线程 FP64 环境完成。七个唯一点分别计算 G、P 两个右端和两套 06.4 条件头。两路缓存各 8 次，按协议强制接受或拒绝，未使用真实采样的接受规则。对绝对密度、二次型、对数行列式、白化向量、独立 LU 和历史点分别保留数值。

| 检查项 | 连续运行结果与边界 |
| --- | --- |
| 旧与新 Gram 局部敏感性 | 06.2 对应四点的高斯绝对密度差最大约 1.26 × 10⁻⁸ nat。原历史 SHA-256 拒绝仍保留。 |
| 同库直接高斯核对 | 独立 LU 的绝对密度差最大 3.78 × 10⁻⁸ nat。G/P 多右端与分别白化的相对差最大 1.95 × 10⁻¹²。 |
| 合并及分量缓存 | 候选 D/B 最大绝对差 8.61 × 10⁻⁸ / 8.63 × 10⁻⁸ nat。修正项差最大 5.94 × 10⁻¹⁰ nat。 |
| 冻结 Hann 窗 | 在锚点、21、25 三点重复标量对照，雅可比误差为零，21 与 25 点对差约 3.08 × 10⁻⁸ nat。 |
| 白化向量 | 加法顺序改变下，候选与直接求解的白化向量相对差最大 1.30 × 10⁻⁹，高于 10⁻¹⁰ 的代数容差量级。各路径自身的三角回代和后向求解残差仍合格。该差异单列，未签收白化坐标等价或 C6.2a 准入。 |

[独立复核](verification.json)确认合并和分量缓存各 3 个恢复后动作与连续运行逐字段一致，白化向量按原始 FP64 字节复核。合并路径 2 次命中、6 次重新投影。分量路径 7 次分量命中、9 次重新投影。两路共保留 5 次拒绝。另有 12 项[输入、窗口与检查点反例](input-and-window.json)被拒绝，覆盖错误域、观测、权重、后端、键、指纹、损坏状态和非有限参数。所有错误路径均未开放保留流。

下一步对两个组装顺序作白化误差归因。分别记录共享模板与直接投影的协方差相对差、舍入和病态方向，在冻结原坐标下复核模型投影、导数与曲率。通过原分母和误差预算后才考虑登记新的完整目标。合并模板命中快约 0.82 秒、未命中约 11.1–11.5 秒，本次为同点开发动作，另有约 20.8 秒固定模板构造。各动作时间仅含记录的投影、组装、分解、密度与两模型头之和，验收计算与 I/O 另计。连续全程约 286 秒，进程历史 RSS 3556098048 字节。未测 A800 独占资源、正式混合或 90 天速度。

## 复算

由仓库根目录运行，设置项目 Python 3.11 与 NumPy/SciPy 环境。将 `BANK` 指向已登记重建舍入 Gram 的只读主源库。使用新的输出路径。

```sh
r=results/research/route-b/v195-c6-1
s=scripts/research/route-b
p=configs/research/route-b/v195-c6-1/protocol.json
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -B "$s/run-tdcii-v195-c6-1.py" --protocol "$p" --bank "$BANK" --out "$out/continuous"
python3 -B "$s/run-tdcii-v195-c6-1.py" --protocol "$p" --bank "$BANK" --resume "$out/continuous" --out "$out/restart"
python3 -B "$s/verify-tdcii-v195-c6-1.py" --protocol "$p" --continuous "$out/continuous" --resumed "$out/restart" --out "$out/verification.json"
python3 -B "$s/audit-tdcii-v195-c6-1-input-and-window.py" --protocol "$p" --bank "$BANK" --continuous "$out/continuous" --out "$out/input-and-window.json"
(cd "$r" && shasum -a 256 -c SHA256SUMS)
```

独立复核亦可直接读取归档 `continuous` 和 `restart` 两目录，无需原始源库。新平台重新运行时分别核对代数残差、白化向量差异、标量与耗时，跨平台不要求逐位复用原缓存。按协议保留开发 B 和确认 A/B 封存状态。LC5.9 与 P6.6.6 原长链继续暂停。
