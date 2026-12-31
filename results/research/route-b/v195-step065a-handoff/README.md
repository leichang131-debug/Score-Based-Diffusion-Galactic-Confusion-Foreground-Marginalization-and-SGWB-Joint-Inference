# 06.5a.3/.4 原件交接入口

[冻结协议](../../../../configs/research/route-b/v195-step065a-handoff/protocol.json) · [核验程序](../../../../scripts/research/route-b/verify-tdcii-v195-step065a-actual-handoff.py) · [工程检查](verification.json) · [v1.9.5 方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.5.pdf)

## 工程核验范围

入口沿用冻结的重建源库以及原始 52 中心、832 对 G/P 的开发范围。三个阶段按白化、收缩、全坐标排列。源、白化和算术分别沿用 4、2、4 ×10⁻¹¹，总上界沿用 10⁻¹⁰。原逐中心通过与失败保留。源库历史 SHA-256 失败及历史源项未证明记录继续留档。

- 两个入口先验证快照指纹及 12 月 30 日归档的不可变前缀，单独重放原始与联合数值报告。预检输出缺失分母。完整入口要求 52 个终态、312 个方向端点和 1,248 个模型端点。现有 7 个独立矩阵重放控制共 42 个方向，沿用登记的归档凭证。
- 完整入口核对原件端逐阶段计算的摘要与快照中每个工件的登记值，再由原独立审计器读取实际工件并重新计算 SHA-256、阶段链接、固定观测、逐坐标计数和数值门槛。完整模式拒绝紧凑包与部分原件。本文收录的紧凑重放缺 24 个终态、138 个方向端点和 576 个模型端点，另有 684 个二进制条目只有快照清单中的摘要。
- 联合白化复用已登记的有理数及向外舍入 Decimal 证明。方向区间重算后核对符号。其他模型族按原完整坐标、独立坐标收缩、固定观测和模型端点证据复验。任何剩余跨零端点会阻断入口并给出对应中心、模型和端点族。此时须补做已登记的全源精确收缩，再按绑定同一原件的独立凭证登记该结果。
- 已验证合成的 52 中心原件清册布局、312 个方向、1,248 个端点验收单元和 8 种拒绝情形。实际全量入口仍待提供封存的完整生产目录与全部源端重哈希凭证。工程测试未签发正式数值交接，未开启 D3、开发 B、确认 A/B 或长链。

## 复核已归档快照

从仓库根目录运行，使用项目 Python 3.11 与原科学依赖。固定 BLAS 单线程，输出写到新的隔离目录。

~~~sh
audit_dir=$(mktemp -d)
snapshot=results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527
prior=results/research/route-b/v194-step065a-joint-whitening-followup
script=scripts/research/route-b
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$audit_dir/evidence/local-replays"
tar -xzf "$snapshot/status.tar.gz" -C "$audit_dir/evidence"
cp "$snapshot/latest-status.json" "$snapshot/latest-joint.json" "$snapshot/matrix-proof.json" "$audit_dir/evidence"
for center in a-008 a-022
do
  cp -R "$prior/original-replays/$center/local-replays/$center" "$audit_dir/evidence/local-replays/"
done
python3.11 -B "$script/check-tdcii-v195-step065a-handoff.py" \
  --compact "$audit_dir/evidence" --out "$audit_dir/verification.json"
cmp "$audit_dir/verification.json" results/research/route-b/v195-step065a-handoff/verification.json
~~~

## 完整交接所需输入

先在原任务只读目录用原快照程序冻结已提交阶段，保留登记的日志前缀。按[已有复算指南](../v194-step065a-joint-whitening-progress/20261230-1527/reproduction.md)重放原与联合报告。将 a-008、a-022 的矩阵凭证绑定新快照，二进制和控制值均须沿用，其他 B4 控制由仓库内原收据校验。源端用原件核验器对全部 52 个中心重算阶段文件，整体或按互不重叠的中心分组汇总，并固定快照与收据指纹。实际完整核验读取可访问的全部原始生产工件。大文件可部署到 A800 上的原件所在地执行，独立收据体积远小于数组。

~~~sh
python3.11 -B scripts/research/route-b/verify-tdcii-v195-step065a-actual-handoff.py complete \
  --evidence "$AUDIT_EVIDENCE" --snapshot-sha256 "$FROZEN_SNAPSHOT_SHA" \
  --production "$ORIGINAL_PRODUCTION" --origin-rehash "$ORIGIN_REHASH" \
  --origin-rehash-sha256 "$ORIGIN_REHASH_SHA" --out "$NEW_NUMERIC_RECEIPT"
~~~

完整入口只签发 .3/.4 数值结论。D3 另需独立合成确认与同坐标逐轴物理标签等准入材料。开发 B、确认 A/B 与原 LC5.9、P6.6.6 长链继续按原协议管理。
