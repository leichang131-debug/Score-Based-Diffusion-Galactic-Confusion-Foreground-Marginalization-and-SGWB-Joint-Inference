# v1.9.5 · 06.5a.3/.4 A800 数值交接

[技术方案](../../../../docs/research-plan/route-ab/route-ab-implementation-plan-v1.9.5.pdf) · [正式交接入口](../v195-step065a-handoff/README.md) · [前次中断回传](../v195-first-parallel/README.md)

## 正式数值交接已签发

北京时间 **2026 年 12 月 31 日 20:30:16** 冻结两路退出后的完整终态。A800 在 **20:44:43** 完成原件复核，签发正式数值收据。范围为冻结重建源库的开发 A 数值交接，覆盖 52 个中心和 832 对固定 G/P 观测。

| 检查 | 正式结果 |
| --- | --- |
| 终态和原始判定 | 52/52。原判 49 通过、3 失败。a-004、a-008、a-022 的原始收据和判定完整留存。 |
| 源端原件 | 156 个阶段，2,392 个工件逐件重哈希，其中 1,192 个为二进制。正式审核器在源端再次检查原件，无缺失。 |
| 联合数值预算 | 312/312 个方向、1,248/1,248 个模型端点通过。有效模型端点最大白化上界为 5.709 × 10⁻¹²，最大总上界为 1.0523 × 10⁻¹¹，低于原限 2 × 10⁻¹¹ 和 10⁻¹⁰。 |
| 模型对照区间 | 843 个负、405 个正，零个跨零未决。 |
| 本机复算 | 快照及三份源端 JSON 通过 SHA-256 校验。原状态、联合数值和预检与源端逐字节一致。全部端点、签收字段和原件指纹逐项核对。 |

a-049 和 a-051 的原全带判定均通过。每个中心复核 4,740 个对角、11,231,430 个严格混合项、24 个模型端点和 12 个独立模型交叉项。三阶段累计分别为 6,168.62 秒和 7,040.29 秒。a-051 的全坐标阶段覆盖 720 批，用时 4,349.43 秒。与上一份 51 中心快照相比，51 个旧终态、阶段指纹均匹配，奇数执行组的耗时和退出日志各追加一行。

[正式数值收据](final/numerical-handoff.json) · [完整终态文本快照](final/evidence.tar.gz) · [全部原件重哈希](final/origin-rehash.json) · [源端日志](final/audit.log) · [本机独立复算](final/verification.json) · [发布比对](final/publication-summary.json) · [a-049 原终态](final/a-049-receipt.json) · [a-051 原终态](final/a-051-receipt.json)

历史源库 SHA-256 拒绝和历史源项等价性缺口仍保留。D3 的独立合成确认及逐轴标签另行验收。开发 B、确认 A/B 继续封存，LC5.9 正式采样与 P6.6.6 长链继续暂停。原始矩阵留在 A800，完整快照包含全部登记日志、终态、数值收据和原件指纹。

### 独立复算

从仓库根目录使用含 NumPy 1.26.4 的项目 Python 3.11 环境。本机复算联合预算和签收绑定。源端已经逐件读取实际矩阵并重哈希。

```sh
release=results/research/route-b/v195-step065a-a800-handoff
audit_dir=$(mktemp -d)
export PYTHONPATH="$PWD/scripts/research/route-b:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
(cd "$release" && shasum -a 256 -c SHA256SUMS)
tar -xzf "$release/final/evidence.tar.gz" -C "$audit_dir"
python3.11 -B "$release/verify-returned-handoff.py" \
  --evidence "$audit_dir" --origin-rehash "$release/final/origin-rehash.json" \
  --signed-receipt "$release/final/numerical-handoff.json" --out "$audit_dir/replayed-verification.json"
cmp "$release/final/verification.json" "$audit_dir/replayed-verification.json"
```

## 51 中心预检归档

北京时间 2026 年 12 月 31 日 19:21:50 的冻结快照已从 A800 完整取回，源端和本机 SHA-256 相同。本机按原程序复算的状态账本、联合上界及预检收据与 A800 版本逐字节一致。原作业继续运行，快照仅含登记日志、收据和文本数值凭证，原始矩阵存于 A800。

| 审核对象 | 已复核 | 冻结分母 |
| --- | ---: | ---: |
| 原终态 | 51，原判 48 通过、3 失败 | 52 |
| 方向端点 | 312，联合界全部合格 | 312 |
| 终态模型端点 | 1,224，全部合格 | 1,248 |
| 原失败 | a-004、a-008、a-022 | 原判保留 |

有效方向白化界最大为 5.70889 × 10⁻¹²，总界最大为 5.81411 × 10⁻¹²。包含已登记原件重放的结果，逐项采用原 2 × 10⁻¹¹ 白化预算和 10⁻¹⁰ 总门槛。1,224 个终态模型区间中有 819 个负、405 个正，均不跨零。符号记录模型对照方向，数值签收的依据为预算和分母。

- a-049 原判通过，逐坐标复核覆盖 4,740 个对角项及 11,231,430 个严格混合项。六个方向、24 个模型端点和 12 个独立模型交叉检查均通过。原三阶段累计 6,168.62 秒。源端另重算三个阶段、46 个已登记工件的 SHA-256，全部吻合。
- a-051 已提交白化和收缩，六个方向均有联合数字上界。冻结快照时全坐标阶段在跑，缺该中心的 24 个终态模型端点。
- 原始 SHA-256 拒绝、历史源项等价性缺口和三个原失败照录。开发 B、确认 A/B 封存，LC5.9 正式采样及 P6.6.6 长链暂停。此次发布的 51 中心预检没有正式交接效力。

[完整预检快照](interim/interim-evidence.tar.gz) · [预检](interim/preflight.json) · [a-049 原件重哈希](interim/a049-origin-rehash.json) · [发布核验](interim/verification.json)

## 终验执行器

[审核脚本](run-final-audit.sh) 在隔离目录等待两路各 26 个终态和退出记录，使用已提交且校验一致的原工具冻结最终快照并复算联合界。随后以低优先级读取 52 中心原始工件，正式入口再独立读取并复核原件与签收条件。源端先生成文本归档供本机复算。如果发生缺件、跨零或超限，保留错误证据并停在该关。

复算紧凑证据时，按[原程序指南](../v194-step065a-joint-whitening-progress/20261230-1527/reproduction.md)解析同结构的归档，再用[正式交接入口](../v195-step065a-handoff/README.md)的预检模式。指纹见 [SHA256SUMS](SHA256SUMS)。
