# C6.2a 历史矩阵溯源与曲率复核

原门槛为 0.01。第 38 条 G 观测、方向 2、节点 17/0/18、步长 \(1/512\) 仍超限。旧全分母 **1/576** 失败，最大预算 **0.01268773385**。第八轮归一化节点本地 D 在同一细步长模板上为 **1/64** 失败，最大预算 **0.01301579781**。两项保留，未签发历史验收。

[冻结协议](../../../../../configs/research/route-b/v1961-d2-variance-pilot/c6-history/protocol.json) · [原件搜索](search.json) · [640 条数值复算](curvature.json) · [独立复核](verification.json)

## 矩阵身份

LC5.4 的三项原件身份来自已归档的 physical.json，06.2 的三项来自 covariance-bank.json。两份清单和重建收据逐项核对一致。重新计算此前六个重建文件的 SHA-256，**6/6** 与各自重建记录一致，**0/6** 与所需历史原件一致。

本机搜索覆盖项目、Codex、临时目录和下载目录，筛查 **338 个候选条目、207 种不同内容**，均无原件匹配。三个同名文件是当前库已开放节点。其余无关文件在搜索报告中用按根目录分组的候选编号标识。Git 路径清单没有同名矩阵。Time Machine 未列出本地快照和已配置目的地。检查时无可复用的 A800 主连接，远端未执行搜索。搜索结果限定在登记的路径和文件类型。

## 曲率预算

所有原始项先按存档的 binary64 数值形成有符号二阶差分，再分别取绝对值并累加，以 \(\max(1,|C_{\rm ref}|)\) 缩放。本次独立复核使用 Decimal 重做同一差分，逐条核对 576 个历史项和 64 个节点本地 D 项。

| 第 38 条 G 的预算项 | 原存档 | 第八轮节点本地 D |
|---|---:|---:|
| LC5.4 与 06.2 Cholesky | 0.00966269697 | 0.00966269697 |
| 06.2 独立 LU 差 | \(5.07425\times10^{-8}\) | \(5.07425\times10^{-8}\) |
| 候选与 06.2 Cholesky | 0.00302498614 | 0.00335305010 |
| 合计 | **0.01268773385** | **0.01301579781** |

前两项扣除后还剩 \(0.0003372522895\) 曲率预算，对应该模板中相对中心的两端似然差和误差不超过 \(1.286515386\times10^{-9}\) nat。第七轮中心相对标量参考的 0.00967065896 是数值诊断，尚无同范围历史原件凭证与联合白化收据。现库参数对仍可按单独收据验收。后续如能取回原件，先验其 SHA-256 与观测坐标，再申请历史复验。若以新库立独立参考，沿用原 0.01 门槛并保留这里的历史失败。

## 离线复验

从仓库根目录使用 Python 3.11 研究环境和 NumPy。数值审计只依赖归档。要重新搜索本机原件，另传新的 identity 输出和本机重建目录。

~~~sh
p=configs/research/route-b/v1961-d2-variance-pilot/c6-history/protocol.json
r=results/research/route-b/v1961-d2-variance-pilot/c6-history
s=scripts/research/route-b
a="$s/audit-tdcii-v1961-c6-historical-trace.py"
v="$s/verify-tdcii-v1961-c6-historical-trace.py"
python -B "$a" --protocol "$p" --curvature-output /tmp/c6-historical-curvature-replay.json
cmp /tmp/c6-historical-curvature-replay.json "$r/curvature.json"
python -B "$v" --protocol "$p" --search "$r/search.json" \
  --curvature "$r/curvature.json" --implementation "$a" \
  --out /tmp/c6-historical-verified.json
cmp /tmp/c6-historical-verified.json "$r/verification.json"
~~~
