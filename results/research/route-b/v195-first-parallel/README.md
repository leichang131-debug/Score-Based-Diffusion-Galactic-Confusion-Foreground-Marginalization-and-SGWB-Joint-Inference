# v1.9.5 首批并行联调

沿用[技术方案第 95–111 节](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.5.pdf)。基线提交为 `9f952b2f940890d4807f7475c4260c863858d92e`。本批完成工程验证和可重放账本。A800 原执行器继续按冻结协议运行。开发 B、确认 A/B 封存，原 LC5.9 正式采样与 P6.6.6 长链继续暂停。

| 工作 | 本次交付 | 结果边界 |
| --- | --- | --- |
| A800 52 中心 | [最新阶段清单](a800/inventory.json)、[回传记录](a800/transfer.json) | 快照有 50 个终态指针，另有 1 个中心提交至收缩，1 个无阶段。完整快照回传中断，22 个新增终态的判定仍待独立复算。 |
| 06.5a.3/.4 | [正式交接入口和工程验收](../v195-step065a-handoff/README.md) | 验收已覆盖合成全分母、42 项控制及 8 类拒绝。实际完整模式尚待 52 个终态和两份原件复算。 |
| C6.1 缓存 | [完整复算](../v195-c6-1/README.md) | 两种缓存恢复逐字段一致，12 类异常被拒绝。组装顺序变化后的白化向量最大相对差约 1.29 × 10⁻⁹，超过 10⁻¹⁰ 诊断线。保留原替换限制。 |
| 两天全带 FP64 | [冻结协议](../../../../configs/research/route-b/v195-first-parallel/fp64-protocol.json)、[原始计时](fp64/timings.csv)、[独立复算](fp64/independent-audit.json) | 本机 CPU 单线程物理密度分解实测。两条稠密路径对原历史预算仍有曲率超限。A800 GPU 及四链资源待验。 |
| E 全成本 | [分项账本和全族工程复核](../v195-step065a-e-cost/README.md) | 3,822 个概率、3,744 个幅度区间在合成夹具与原算法一致。实际物理费用上界仍待测，样本量未签发。 |

## A800 进度的证据口径

北京时间 **2026-12-31 17:46:33** 冻结的快照清单中，偶数组 26 个终态，奇数组 24 个终态。a-049 已提交白化、收缩，服务器查询时正执行全带坐标收缩。a-051 在已提交清单中缺席。按阶段数预计对应 306 个方向和 1,200 个模型端点，实际数值仍须读取收据核对。

原快照工具的服务器 SHA-256 与仓库一致。服务器已保存全量文本快照并输出 7,280,159 字节的归档摘要。SSH 在收到 98,304 字节后断开。仓库保留[收到的原始前缀](a800/status.tar.gz.partial)，从其中完整覆盖的清单提取 51 个中心，并对照冻结的 52 中心名单。28 个旧终态指纹与[12 月 30 日已独立验证的归档](../v194-step065a-joint-whitening-progress/20261230-1527/README.md)一致，原 25 通过、3 失败仍可核复。22 个新增终态只确认有指纹，尚无通过或失败的统计。原三项失败和历史源库 SHA-256 拒绝保留。

从仓库根目录运行以下命令，输出使用新路径。重连后先读最新账本和收据，再从剩余字节恢复旧快照，整包核对 SHA-256 后才进入全量复算。

~~~sh
data=results/research/route-b/v195-first-parallel/a800
work_dir=$(mktemp -d)
python3 -B scripts/research/route-b/verify-tdcii-v195-a800-snapshot-prefix.py \
  --source "$data/status.tar.gz.partial" --transfer "$data/transfer.json" \
  --out "$work_dir/inventory.json"
cmp "$data/inventory.json" "$work_dir/inventory.json"
~~~

## 本机 FP64 计时和精度

采用重建库已登记的七个舍入 Gram，按静态谱表和两天等臂固定 Hann 观测约定完成 4,740 实维矩阵。冻住 26 个主要节点及四个额外节点，复用公开的 64 条历史 G 和 2 条 G/P。每条稠密路径独立核对 325 个参数对，共 21,450 个主比较。另选六节点运行原无截断 Hann 树。各路径都输出原 XYZ 归一化密度，并与同矩阵带主元 LU 复核。两条稠密路径交替顺序执行。A800 查询时 GPU 利用率为 99%，本轮未在共享设备上启动候选计时。

| FP64 路径 | 节点 | 分解中位 秒 | 组装至求值中位 秒 | 原同域代数检查最大相对差 | 历史 G 缩放曲率上界 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原坐标稠密 Cholesky | 30 | 0.760 | 11.293 | 1.132 × 10⁻¹⁰ | 0.012688 |
| 固定 Hann 后稠密 Cholesky | 30 | 0.752 | 11.963 | 2.269 × 10⁻¹⁵ | 0.010231 |
| 原全秩 Hann 树 | 6 | 7.032 | 17.517 | 2.207 × 10⁻¹⁵ | 六点控制，未作全分母判定 |

固定 Hann 稠密的分解计时单列窗变换，变换中位另为 0.680 秒。原 Hann 树的分解计时包含内部窗变换。稠密候选组装中位 10.525 秒，全程 510.69 秒含带主元 LU、代数和证据生成，峰值 RSS 约 3.06 GiB。各路径同矩阵 LU 的最大绝对密度差 ≤6.57 × 10⁻⁸ nat。同一重建矩阵的两条稠密路径均过点对、方向及曲率检查。对原归档严格目标合并参考不确定度后，历史 G 曲率超过原 0.01。原坐标路径的代数残差也超过 10⁻¹⁰。预算、失败和适用域分别归档，不签发 C6.2 或 C6.4 准入。

[原始逐点部件](fp64/nodes.json) · [运行收据](fp64/run.json) · [历史 A800 完整调用](../v193-step0608/README.md)

计时包含单次参数矩阵的组装、分解和 66 条固定观测的求值，用于判断热点。原 C6.4 的分层稳态调用分母、单链与四链成本及第 137 步恢复另行验收。该组白化诊断用于高斯 D，学习头换坐标仍须专门核验。

~~~sh
b=results/research/route-b/v195-first-parallel
p=configs/research/route-b/v195-first-parallel/fp64-protocol.json
work_dir=$(mktemp -d)
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B scripts/research/route-b/audit-tdcii-v195-fullband-fp64.py \
  --protocol "$p" --run "$b/fp64" --out "$work_dir/independent-audit.json"
cmp "$b/fp64/independent-audit.json" "$work_dir/independent-audit.json"
~~~

重新测速时，以 `benchmark-tdcii-v195-fullband-fp64.py --protocol "$p" --bank "$BANK" --out "$work_dir/fp64"` 运行。BANK 指向已登记的只读重建库，代码逐带重验指纹。重跑的时间受平台和并发负载影响。
