# v1.9.4 · 06.5a B5/B6 与 C1–C5 并行验收

本轮使用本机隔离目录。B 工作线完成最终交接验收器的工程准备，C 工作线测量可移植和分块 FP64 内核并重放冻结控制。A800 原计算、开发 B、确认 A/B 和两项原长链维持原状态。

[冻结协议](../../../../configs/research/route-b/v194-step065a-bc-readiness/protocol.json) · [原方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.4.tex)

## B5/B6 最终交接预验收

- 合成完整面板覆盖 **52 个终态、312 个方向端点、1,248 个模型端点**。有理数与向外舍入实现各自重建带符号区间。独立程序另以 Decimal 重算端点并核对阶段指纹。补充区间包含 312 正、936 负的已知答案。合成跨零端点经已登记的精确收缩反例解决。19 项拒绝测试和 3 项未舍入数值边界判定通过。实际快照的单一签收标志被篡改时，程序拒绝生成收据。每项预算用未舍入数据复核，沿用源、白化、算术各 4、2、4 乘 10⁻¹¹ 和总门槛 10⁻¹⁰。
- 当前归档的原始快照、矩阵证明、联合审计和前序摘要均逐字节复现。28 个终态中原判 **25 通过、3 失败**。a-004、a-008、a-022 的失败及其原件指纹照录。已覆盖 174 个方向端点和 672 个模型端点，尚缺 **24 个终态、138 个方向端点、576 个模型端点**。684 个二进制工件只在该紧凑包中记录指纹。预检可对另外提供的不可变原件重算 SHA-256，并逐中心列出缺项。
- 实际交接需要原件及独立复核收据齐套，再按正式签收协议登记。合成入口会拒绝实际快照。预检入口可检查后续快照的前序一致性，重放两套归档审计并生成待办清单。模型区间的符号单独交付，物理优劣按后续注册试验裁决。

[B 工程验收](b-handoff-readiness.json) · [实际预检](b-actual-preflight.json) · [合成独立复算](b-synthetic-independent.json)

## C1–C3 实际形状与分项计时

从冻结重建源库复算 720 批的已登记指纹和批尺寸。按原 n²k 代理，深度 2,048 占工作量 **76.46%**，前 360 批占 **19.52%**，最后 90 批占 **21.67%**。对照 macOS 原 Accelerate split DSYRK、NumPy 回退、可移植 SciPy DSYRK、512 分块对角 DSYRK 与非对角 DGEMM。每批先用 β=0 计算乘积，随后独立加到上三角，保留原批序及四套区间累加器。

| 活跃矩阵 | macOS 原 DSYRK | NumPy 回退 | 可移植 DSYRK | 分块 DSYRK/DGEMM |
| --- | ---: | ---: | ---: | ---: |
| 2,514 × 72 | 11.8 / 11.9 | 22.2 / 22.4 | 18.9 / 19.1 | 13.3 / 13.3 |
| 3,756 × 448 | 41.1 / 41.5 | 153.9 / 154.2 | 133.9 / 134.5 | 118.5 / 118.6 |
| 4,740 × 2,048 | 151.4 / 151.7 | 872.7 / 874.5 | 823.4 / 824.4 | 810.3 / 818.4 |

单位为毫秒 CPU 时间，中位数／P95，各五次试验。

本机峰值 RSS 约 1.24 GB。三点合成计时按冻结 720 批的工作量加权，单一上三角矩阵的预测 CPU 时间为原 macOS 路径 67.19 秒、NumPy 回退 357.44 秒、可移植 DSYRK 334.38 秒、分块 324.82 秒。此估计未计全部证书矩阵、逐源白化、独立谐波、I/O 与收尾。现有 GPU 隔离资源未登记，本轮只测 CPU。

[内核计时、数值反例与恢复](c-kernel-receipt.json) · [分母及原始计时独立复算](c-independent-kernel-receipt.json)

## C4–C5 数值控制与采纳

两套候选均核对 **8,256 个**精确微增量、四套原区间累加器及小维高精度弱坐标。两个候选均在真实子进程中于第 3 批算完但未提交时终止。新进程从第 2 批提交点恢复，6 批终态和连续运行逐位一致。受损、缺失、脏或不匹配的检查点均被拒绝。本轮恢复测试使用隔离夹具。原物理执行器沿用冻结的阶段提交规则。

| 冻结控制 | 系数批次／源 | 每路径弱坐标 | 候选最大相对白化界 | 候选最大相对总界 |
| --- | --- | ---: | ---: | ---: |
| a-012 | 720／218,547 | 32 | 1.239e-12 | 1.862e-12 |
| a-010 | 720／218,547 | 32 | 1.239e-12 | 1.862e-12 |
| a-040 | 720／218,547 | 32 | 1.239e-12 | 1.862e-12 |

a-012 另选三个原批逐格复核，每路径共 21,453,171 个上三角元素。最大批四组原证书累加的单次 CPU 耗时为 macOS 原路径 1.224 秒、NumPy 4.578 秒、可移植 4.242 秒、分块 4.150 秒。保留独立谐波与原坐标归档对照。

[a-012 控制](c-control-a-012.json) · [a-010 控制](c-control-a-010.json) · [a-040 控制](c-control-a-040.json) · [物理控制独立复算](c-independent-controls.json)

a-012 还执行了一次完整分块候选复算。复核 4,740 个对角项、11,231,430 个严格混合项、全部 720 批和 24 个模型端点，沿用原独立谐波和归档坐标片。对角和混合的最大相对总界分别为 1.862e-12、2.057e-12。完成时累计 CPU 1972.3 秒，壁钟 1989.5 秒，峰值主存 4.42 GB。原提交的坐标阶段壁钟为 1275.9 秒。该历史值用于核对量级，本轮未在相同负载下复跑整阶段原路径。分块候选通过该控制中心的原数值验收。

本机保持原生产内核。可移植与分块候选的实际 Linux CPU 成本、峰值资源与物理场景下的整中心收益仍需在独立资源上复核。没有改动 A800 正在使用的后端。

[全源控制](c-a012-candidate-receipt.json) · [全坐标原始数值](c-a012-candidate-science.json) · [独立复算](c-independent-a012.json)

## 复现

在仓库根目录使用项目 Python 3.11 环境。C 的原高精度验收还使用 mpmath、本地 C 编译器和冻结重建源库。可在 environments/triangle-gb 的依赖环境运行，将本地路径指向已绑定收据的不可变输入。测速结果随平台及系统负载变化。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PWD/scripts/research/route-a"
P=configs/research/route-b/v194-step065a-bc-readiness/protocol.json
S=scripts/research/route-b
A=results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527
W=results/research/route-b/v194-step065a-joint-whitening-followup
tmp_065a=$(mktemp -d)
python -B "$S/verify-tdcii-v194-step065a-final-handoff.py" --protocol "$P" \
  --self-test --export-synthetic "$tmp_065a/synthetic" --out "$tmp_065a/b.json"
python -B "$S/verify-tdcii-v194-bc-synthetic-independent.py" --protocol "$P" \
  --bundle "$tmp_065a/synthetic" --index-sha256 "$(shasum -a 256 "$tmp_065a/synthetic/index.json" | cut -d ' ' -f1)" \
  --out "$tmp_065a/b-independent.json"
tar -xzf "$A/status.tar.gz" -C "$tmp_065a"
cp "$A/latest-status.json" "$A/latest-joint.json" "$A/matrix-proof.json" "$tmp_065a/"
mkdir "$tmp_065a/local-replays"
for control in a-008 a-022; do
  cp -R "$W/original-replays/$control/local-replays/$control" "$tmp_065a/local-replays/"
done
python -B "$S/verify-tdcii-v194-step065a-final-handoff.py" --protocol "$P" \
  --preflight-actual "$tmp_065a" --out "$tmp_065a/b-preflight.json"
python -B "$S/benchmark-tdcii-v194-step065a-c-kernels.py" --protocol "$P" --out "$tmp_065a/c.json"
python -B "$S/verify-tdcii-v194-step065a-c-benchmark.py" --protocol "$P" \
  --receipt "$tmp_065a/c.json" --out "$tmp_065a/c-independent.json"
~~~

物理控制需要将 BANK 指向已冻结的主源库，CONTROLS 指向已提交控制白化工件，SHEETS 指向独立坐标片，PREVIOUS 指向已通过的连续 a-012 原阶段目录。

~~~sh
python -B "$S/verify-tdcii-v194-step065a-physical-rank-update.py" --protocol "$P" \
  --bank "$BANK" --controls "$CONTROLS" --reference-sheets "$SHEETS" --center a-012 \
  --real-batches --out "$tmp_065a/control-a-012.json"
for control in a-010 a-040; do
  python -B "$S/verify-tdcii-v194-step065a-physical-rank-update.py" --protocol "$P" \
    --bank "$BANK" --controls "$CONTROLS" --reference-sheets "$SHEETS" \
    --center "$control" --out "$tmp_065a/control-$control.json"
done
python -B "$S/audit-tdcii-v194-step065a-physical-rank-update.py" --protocol "$P" \
  --controls "$tmp_065a" --out "$tmp_065a/c-independent-controls.json"
python -B "$S/replay-tdcii-v194-step065a-a012-candidate.py" --protocol "$P" \
  --bank "$BANK" --previous "$PREVIOUS" --reference-sheets "$SHEETS" \
  --backend tiled_dsyrk_dgemm --out "$tmp_065a/a012-tiled"
~~~
