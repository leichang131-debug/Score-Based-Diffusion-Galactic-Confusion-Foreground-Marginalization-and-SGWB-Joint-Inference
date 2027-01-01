# 工作线 E · 尾部全成本复核

**没有候选网格获得 48 CPU 核时的物理全流程凭证。** 原 v1.9.5 [全成本账本](../../v195-step065a-e-cost/cost-ledger.json)逐字节复现。[新账本](cost-review.json)加入回放实测、52 中心墙钟和聚类条件下的计数通过概率，保持正式样本量为空。物理先导还需 06.5a.6 的双种子锁定。同一物理坐标下的事件率、回退率、全族成本与独立复算须随候选一同冻结。

## 实测和归档

- [同键投影实测](projection-repeat.json)覆盖 218,547 个源的合成输入、720 批及 60／192／4,740 维三窗。16 对全观测与直接投影的 4,608 个边际和 96 个联合指示全部一致，最大差 \(3.55\times10^{-15}\)。自然样本中联合正例为零，另用阈值正例和强制回退验证分支。16 对合成观测的两档幅度分位均落在样本最大值。完整回退、断点恢复及输入拒绝通过。因子和缓存中位合计 1.8205 CPU 秒/中心。128 对热点均摊 0.0100 CPU 秒/对。单次强制回退用时 0.3136 CPU 秒。
- [归档复核](archive-repeat.json)重读 4 个开发中心、64 对现有 G/P 及其键、排序和分位数。原白化坐标缺件的限制仍在。该复核仅统计已保存投影。
- [重抽复跑](tail-stream.json)在 4,096 次深度核对全部 3,822 个概率和 3,744 个幅度区间及恢复，另复验一个方向的 4,194,304 次概率和幅度端点。仅有单列全深度时间及此前六端点成本，真实规模的全深度全族 CPU 仍缺实测。
- 核对 52×3 个 [A800 阶段计时](../../v195-step065a-a800-handoff/final/evidence.tar.gz)及检查点内指纹。构造坐标、收缩及全坐标耗时中位数分别为 467.6、1,727.1、4,248.6 **墙钟秒**。另记录中断、复用及作业计时。这些是已签数值交接的历史工作量。新流程还需物理 CPU 计时，可按收据身份复用的项目逐项抵扣。既有 a-012 的 1,972.26 CPU 秒仅作为旧完整坐标路径的量级压力测试。

## 候选网格

**v1.9.6.1 勘误**　原表后四行将 ICC = 0.001 的结果写进 ICC = 0.01 栏。原 512 × 64 行对应的情景正确。修订表按[原始账本](cost-review.json)的中心数、重复数与 ICC 键生成，保留极小概率的对数精度。原始计时和冻结判定均未改变。

假定 13 层相互独立，每层使用全带 G 匹配参考的罕见联合事件率约 $1.008\times10^{-4}$。ICC 表示同一中心重复间的相关系数。各 ICC 列给出所有层均达到至少 40 个事件、至少 12 个贡献中心的概率，取值为 0 到 1。实际物理 P 的事件率、ICC、覆盖、区间精度和联合功效尚待验证。

核时列包含新合成计时和可用的历史六端点归约计时。余秒列在此基础上计入 1% 回退，按 48 CPU 核时预算折算，负值表示仅这些分项就已超预算。

<!-- v1961-icc:begin -->
| 每层中心 × 重复 | 合成已测项核时 | 计 1% 回退后余秒/中心 | ICC = 0 | ICC = 0.001 | ICC = 0.01 | ICC = 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 64 | 4.756 | 23.1885 | 4.49e-372 | 8.40e-317 | 7.07e-163 | 1.72e-111 |
| 8,457 × 64 | 75.150 | -1.0897 | 0.80018529 | 0.77184973 | 0.53183489 | 0.10967484 |
| 2,115 × 256 | 33.455 | 1.1017 | 0.80129519 | 0.68687690 | 0.15382521 | 2.28e-6 |
| 1,058 × 512 | 26.941 | 3.9067 | 0.80276775 | 0.58108637 | 0.04266060 | 1.33e-18 |
| 529 × 1,024 | 23.038 | 9.8565 | 0.80276775 | 0.40790179 | 0.00027463 | 8.89e-40 |
<!-- v1961-icc:end -->

512 × 64 的计数概率极低。8,457 × 64 的已测部分超预算。其余三档在低相关情形尚有余量，给定 ICC = 0.01 时计数概率均低于 0.8，且尚缺真实成本与分层功效。保留完整的 48 核时上界、Bonferroni 区间、固定观测导数、半宽、事件与中心条件，开发 B 继续封存。

在仓库根目录执行 `python3 -B docs/research-plan/route-ab/v1.9.6.1-audit/icc_report.py` 可核对两份报告、[勘误收据](../../../../../docs/research-plan/route-ab/v1.9.6.1-audit/icc-report-check.json)及列错位等反例。追加 `--write` 可从同一账本重建表格、总报告对应行及收据。

## 重放

从仓库根目录，使用 Python 3.11 与项目 NumPy、SciPy。前三份工程结果用原入口复跑，正式成本审计读取归档与同次回放结果。CPU 用量随设备变化。结果中的分母、阶段指纹、逻辑判定及各敏感性公式可逐项比对。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
s=scripts/research/route-b
p=configs/research/route-b
r=results/research/route-b
python3 -B "$s/audit-tdcii-v195-e-full-cost.py" \
  --protocol "$p/v195-step065a-e-cost/protocol.json" \
  --family "$r/v195-step065a-e-cost/full-family-synthetic.json" --out "$d/ledger-replay.json"
python3 -B docs/research-plan/route-ab/v1.9.6-audit/tail_stream.py --root . --out "$d/tail-stream.json"
python3 -B "$s/benchmark-tdcii-v194-tail-projection-fast.py" \
  --protocol "$p/v194-step065a-tail-engineering/protocol.json" --out "$d/projection-repeat.json"
python3 -B "$s/verify-tdcii-v194-tail-archive.py" \
  --protocol "$p/v194-step065a-tail-engineering/protocol.json" --out "$d/archive-repeat.json"
python3 -B "$s/audit-tdcii-v196-tail-cost.py" \
  --protocol "$p/v196-first-parallel/protocol.json" --inputs "$d" --out "$d/cost-review.json"
~~~
