# v1.9.6.1 开放工件复算

本轮核对[原始提交 407a54d](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/407a54d23e4e0d06a72089d62174437271fd7a73)的 65 个发布指纹。三份已更新的 README 按原提交读取，其他 62 个文件逐一检查当前工作树。新报告的 ICC 校验见[勘误检查](../icc-report-check.json)。六个脚本、14 个输出和四份原验收重放结果的指纹见[复算收据](replay.json)。

仅重放开发 A 的四个控制中心及已有 R5 合成单元。继续封存开发 B 和物理确认 A/B。没有开启 D2 独立确认、D3 拟合或两条历史长链。以下结果用于制定后续实验，不改变原有准入判定。

## 怎样解读

- [逐轴区间证明](bounds.py)读取原标签、Gram 与双迹系数的误差区间。用整数平方根向外包住 135 位二进制定点根，用有理数比较。浮点扫描只选择支持参数。对每个方向令 $x_j=\delta_j^2(u^\mathsf{T}w_j)^2\le c_j$。任意 $t\ge0$ 下有 $tx_j^2-x_j^3\le y_j^2(t-y_j)$，其中 $y_j=\min(c_j,2t/3)$。按组取和、组间取最大值，得到给定四阶下界时的六阶下界。若该下界仍高于物理六阶上界，便可排除联合匹配。结果见[逐轴表](bounds.csv)和[汇总](bounds.json)。
- 表中轴号从零开始。固定字典至少排除 516 个精确联合匹配方向，同时放宽至相对误差 5% 时至少排除 374 个。列名含 nested 的诊断额外假设保留原轴和两组、扩充后各组分析算子范数平方不高于 $1+10^{-8}$。该假设下至少排除 384 个精确匹配方向。未排除不保证可行，未实际训练扩秩模型。
- [连续边界](frontier.py)根据原四阶可行见证，计算完整四阶平方误差不高于 D 时的双迹恢复比例。[区间](frontier.json)采用标称 FP64 的可行点和切线支持界。a-010 达到 300 次迭代上限，双边差约 $2.01\times10^{-7}$。正式区间结果仍以原 20 项[精确复核](qp-replay.txt)为准。
- [物理投影](moments.py)读取原 720 批、218,547 个源的实余弦和正弦系数。逐批检查 SHA-256、源 ID 与行覆盖，核对白化坐标、双分量逆、原模型头和质量。每源投影方差为 $v_s$，则 $-\kappa_4=1.5\sum_s v_s^2$，$\kappa_6=10\sum_s v_s^3$。原四阶标签最大相对差 $8.36\times10^{-13}$ 以下，六阶为浮点开发诊断。原源库历史 SHA-256 拒绝记录保留。
- [逐项结果](moments.csv)覆盖每中心 256 个基底方向和 24 个额外探针。每方向记录无双迹约束的逐中心 QP 见证及原 E_group、B、去 DSM 各两种子，共 7,840 行。[模型汇总](moments.json)在各方向集合上用误差平方和除以物理累积量平方和。D 的基准比为 1。方向共享中心，不能按轴增加独立重复数。QP 见证和旧 B 权重分开解读。
- [混合强度](strength.py)对表内位移作解析变换 $\delta'=\delta(0.5/\lambda')^{1/4}$。四阶质量保持不变，六阶乘 $\sqrt{0.5/\lambda'}$。[结果](strength.json)只涉及已归档投影，无新模型的归一化、梯度或尾部验收。[对称分布限制](symmetric_limits.json)另用标准化活跃分量满足 $m_6\ge m_4^2$ 得出必要条件 $\kappa_6\ge b^2/\lambda+9b-6\lambda$，其中 $b=-\kappa_4$。
- [初始化](init.py)按输入指纹重放 72 个弱信号单元。[数组](init.json)前两项依次表示第零步过量修正与低估，真实网络读出另含弱探针。常量对照隔离输出偏置和裁剪。[R5 汇总](d2.json)按设计格、层与配对重复计算方差。弱块梯度范数与实际 Adam 更新量应分别分析。
- [计数计算](diagnostics.py)对每层中心用二项或 Beta-Binomial 递推，在给定贡献中心数时卷积正事件计数。单层至少 40 个事件、至少 12 个贡献中心。13 层独立时取单层概率的十三次方。[ICC 表](icc.csv)采用原高斯参考率，列值为概率。合成外推核时含 1% 回退与账本中已有的部分归约。[最少中心数](sensitivity.json)在 ICC=0.01 时搜索首次达到 80% 的整数中心数并检查其前一项，计时按热点中位数与 1% 回退外推，未计归约。两种成本口径均不足以签发正式物理样本量。

## 运行

在保留原提交历史的仓库根目录，使用项目 Python 3.11、NumPy、SciPy、PyTorch 及其依赖。下列命令在新目录中生成结果，默认重用包内的逐项投影。若已具备本地重建库，可事先把环境变量 BANK_ROOT 设为包含 primary、charts 与 whitening 的开发 A 根目录。此时重新读取四个已开放中心与 720 批逐源系数。禁止使用 Python 的 -O 选项。

~~~sh
set -e
a=docs/research-plan/route-ab/v1.9.6.1-audit/reanalysis
out=$(mktemp -d)
cp "$a"/*.py "$out/"
s=scripts/research/route-b
p=configs/research/route-b/v196-first-parallel
r=results/research/route-b/v196-first-parallel
export PYTHONPATH="$PWD/src:$PWD/$s"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$out/bounds.py"
python3 -B "$out/frontier.py"
python3 -B "$out/init.py" > "$out/init.json"
if test -n "${BANK_ROOT:-}"
then
    python3 -B "$out/moments.py"
else
    cp "$a/moments.csv" "$out/"
fi
python3 -B "$out/diagnostics.py"
python3 -B "$out/strength.py"
python3 -B "$r/capacity/verify-exact.py" "$r/capacity" > "$out/qp-replay.txt"
python3 -B "$s/audit-tdcii-v196-d2-round5.py" --protocol "$p/d2-round5-protocol.json" --directory "$r/d2-round5" --out "$out/r5-verified.json"
python3 -B "$s/verify-tdcii-v196-c6-1-exact-cache.py" --protocol "$p/cache-protocol.json" --parent "$p/protocol.json" --raw "$r/cache/raw" --runner "$s/run-tdcii-v196-c6-1-exact-cache.py" --out "$out/cache-verified.json"
python3 -B "$s/check-tdcii-v196-first-parallel.py" --out "$out/closeout-verified.json"
cmp "$out/qp-replay.txt" "$r/capacity/verification-exact.log"
cmp "$out/r5-verified.json" "$r/d2-round5/independent-audit.json"
cmp "$out/cache-verified.json" "$r/cache/verification.json"
cmp "$out/closeout-verified.json" "$r/closeout.json"
python3 -B - "$a" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
a, out = map(Path, sys.argv[1:])
receipt = json.loads((a / "replay.json").read_bytes())
for group in ("script_sha256", "replayed_outputs_sha256_csv_lf"):
    for name, expected in receipt[group].items():
        path = out / name
        if not path.exists() and name == "moments.json":
            print("Skipped source pass", name)
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(name)
print("Replayed artifacts agree")
PY
~~~

复算收据指纹对应本次单线程环境。不同线性代数库或优化器版本可能出现浮点差异，如出现指纹差异请保留复算文件，逐项核对原始量和边界。
