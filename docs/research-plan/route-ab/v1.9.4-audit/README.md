# 06.5a 开发 A 的并行方案与复算依据

[v1.9.4 技术执行补充方案](../route-ab-implementation-plan-v1.9.4.pdf) · [归档复算记录](verification.json) · [文件校验清单](SHA256SUMS)

复算固定于 [3420be50ed](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/3420be50ed31ba5d8d430633678e4dc34348a8e9) 的 [2026-12-30 晨间 A800 快照](../../../../results/research/route-b/v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence/)。北京时间 08:41，20 个中心已有终态，17 个数值通过，3 个失败。另有 2 个中心完成了方向阶段，故方向端点计算覆盖 22 个中心。所有分母均取自这一历史截点。

**材料限于开发诊断。** 两天等臂 4,740 实维采用[重建源库冻结清单](../../../../configs/research/route-b/v193-step065a/development-reference.json)。[原始源库 SHA-256 未通过记录](../../../../results/research/route-b/v193-step065a-numerical-repair/input-rejection.json)及三个失败中心的结论保留。新旧源库的历史等价性未获证明。本轮没有变动[原执行器](../../../../configs/research/route-b/v193-step065a/formal-executor.json)，没有签发补充收据、启用保留流或恢复两项长链。

## 复现

从仓库根目录运行。核验环境为 Python 3.11.14、NumPy 1.26.4 和 SciPy 1.13.1。保留 Python 断言。探针字节不同会触发拒绝。CSV 保留原始 CRLF 行尾。

~~~sh
set -e
REVIEW=docs/research-plan/route-ab/v1.9.4-audit
(cd "$REVIEW" && shasum -a 256 -c SHA256SUMS)
D="$(mktemp -d)"
OPENBLAS_NUM_THREADS=1 python3.11 -B "$REVIEW/recheck.py" "$D" > "$D/diagnostics.txt"
python3.11 -B "$REVIEW/paired.py" "$D" > "$D/paired.txt"
for f in direction original_risks cold_seconds scalar_diagnostic; do
    cmp "$D/$f.csv" "$REVIEW/evidence/$f.csv"
done
cmp "$D/diagnostics.txt" "$REVIEW/diagnostics.txt"
cmp "$D/paired.txt" "$REVIEW/paired.txt"
~~~

上面两步只读取仓库归档，沿用[分层及重抽协议](../../../../configs/research/route-b/v193-step065a/protocol.json)、[52 个中心注册表](../../../../results/research/route-b/v193-step065a/development-a-registry.json)及[原重抽索引指纹](../../../../results/research/route-b/v193-step065a/independent-verification.json)。另有冻结源库本地副本时，将 `BANK` 设为含 `source-bank.json` 的目录，继续执行下列三行。大型二进制文件不随包发布。

~~~sh
python3.11 -B "$REVIEW/batch_profile.py" "$BANK" "$D" > "$D/batch_profile.txt"
cmp "$D/batch_profile.txt" "$REVIEW/batch_profile.txt"
cmp "$D/batch_profile.csv" "$REVIEW/evidence/batch_profile.csv"
~~~

本次重放核对了 720 个系数批次，五份 CSV 与三份日志逐字节一致。另从归档 18 项本机计时重算中位数并保留首次结果。如需在另一机器试测，可运行 `python3.11 -B "$REVIEW/microbench.py" "$D"`，记录新环境与线程设置。计时会随平台和负载变化。

## 联合上界的条件

令 $F_*$ 为同一协方差的精确因子，$F_r$ 为双分量参考，$E=F_r^{-1}F_*-I$，$\|E\|_F\le\epsilon$。相位余弦和正弦的加权源矩阵 $H$ 需满足 $HH^\top/2\preceq\kappa F_*F_*^\top$。令 $U=F_*^{-1}H$。探针按行组成 $P$。所有方向共享同一 $E$，故

$$
\sum_i d_i^2=\|PEU\|_F^2\le 2\kappa\epsilon^2\Lambda,\qquad
d_i=\|p_i^\top EU\|_2,\quad\Lambda=\max_i\sum_j|(PP^\top)_{ij}|.
$$

用精确二进制有理数计算 Gram 行和，得到 $\Lambda\le1.3268184020295297$。不假设 24 条投影正交。保留原有四阶包络 $h_i=(8Q_i^+/3)^{1/4}$、单方向上界 $D_i=\sqrt{2\kappa}\epsilon\|p_i\|_2$ 和模型投影上界 $m_i$。四次幂增量的高次项以 $D_i$ 包住，保留一个 $d_i$，其系数为

$$
c_i=\tfrac34m_i[4h_i^3+D_i(6h_i^2+D_i(4h_i+D_i))].
$$

由柯西不等式，未归一化的因子项可取旧界与 $\epsilon\sqrt{2\kappa\Lambda}\,\|c\|_2$ 的较小值。按原正下界归一化，另加原双分量求解误差。算术误差单列。复算取有理数运算和向上舍入。输入上界来自原收据，没有独立重建全部大型二进制矩阵。正式程序需独立核验其前提，特别是因子相乘顺序、共同协方差、支配关系、舍入与投影。分母非正或不满足前提时拒绝签发。源项、白化、算术和总门槛分别保留 $4,2,4,10$ 乘 $10^{-11}$。

## 解读输出

| 材料 | 可复核结论与适用范围 |
|---|---|
| [方向端点](evidence/direction.csv) | 22 个中心各 6 个方向端点。旧白化预算超限 15 项，候选联合界为 0 项。最大联合白化上界约为 $8.192\times10^{-12}$。仅对已有方向输入成立。 |
| [原带符号区间](evidence/original_risks.csv) | 20 个终态各 24 项，保留失败行。按 `original_numeric_pass` 区分。原通过中心中，a-010、a-014、a-015、a-018、a-020 两种子完整四阶误差差均为正。 |
| [固定方向缩放](evidence/scalar_diagnostic.csv) · [配对比较](paired.txt) | 固定四阶张量方向，按 $sK$ 计算 $L(s)=s^2Q-2sC$，其中 $Q=\lVert K\rVert_F^2$，$C=\langle K,K_P\rangle$。中点最优 $s=C/Q$ 不含密度约束，不能用作混合系数或逐中心训练标签。只用 17 个原数值通过中心比较两套 B 相对去 DSM 的结果，分别有 7 和 11 个中心改善。 |
| [低 ACC、白化和尾部诊断](diagnostics.txt) | 低 ACC 低峰层沿用原 262,144 次整中心重抽，983 次全部选到 a-014。两个种子未除正尺度的校正上界约为 +0.76038 与 +1.02627。尾事件样本量按独立二项模型估算，尚未计入中心相关和同时覆盖。 |
| [冷启动阶段耗时](evidence/cold_seconds.csv) | 11 个中心按各阶段内部用时求和，全坐标占 64.99%。未计排队、审计和回传。 |
| [批形状](evidence/batch_profile.csv) · [工作量分布](batch_profile.txt) | 按逆序取源批次，$n$ 为保留后缀宽度，$k$ 为源数的四倍。$n^2k$ 近似四射线 Gram 工作量，$k=2048$ 占约 76.46%。批数占比和墙钟占比应分开估计。 |
| [本机计时](evidence/local_kernel_times.csv) · [原计时日志](benchmark.txt) | Darwin arm64 合成输入，3 个形状各 2 种方法，预热后各计时 3 次。检查小增量和部分坐标，尚无 A800 加速或完整内核等价性结论。 |

## 任务顺序

1. 两组原作业继续，按相同 52 个中心保留原始成功和失败。同步登记独立补充验收，先用已知答案、退化例、控制中心和原失败案例验证，再统一复核 312 个方向端点并整合 1,248 个模型端点。原始判定保留。
2. 并行开发缓存和高精度矩阵内核、频带高斯求解器、尾部样本量设计和合成模型测试。开发 B、确认 A/B 封存。资源不足时优先保证原任务。
3. 完成新基准数值交接后，先比较固定方向逐轴校准和扩秩，再测试方向调整。先独立验证新密度，再用新的开发数据筛选，不能在同一批中心调参后声称独立验证。
4. 开发 A 形成可行方案，再开展独立开发 B。通过错误通过率与联合功效验证后，签发确认 A 样本量。06.5a 正式通过才进入 06.5b。保留历史失败和两项长链暂停状态。
