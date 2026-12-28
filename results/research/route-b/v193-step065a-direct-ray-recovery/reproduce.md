# 逐源复算和证据核验

以下命令在仓库根目录，用 Triangle-GB Python 3.11、clang 和单线程 BLAS 运行。原始源库文件使用已核验的本地持久备份。打开新临时目录并核对两个 `source-bank.json` 的 SHA-256。可先运行优先端点，随后按内存预算逐中心复跑。较慢的逐坐标基准使用同一组参数。

```bash
e=results/research/route-b/v193-step065a-direct-ray-recovery
p=results/research/route-b/v193-step065a-spatial-whitening-recheck
s=scripts/research/route-b
work=$(mktemp -d)
bank=/Users/leichang/Documents/Codex/tdcii-spatial-065a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="src:$s:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
shasum -a 256 "$bank"/path-{a,b}/source-bank.json
for side in a b; do
  label=$(printf '%s' "$side" | tr '[:lower:]' '[:upper:]')
  python "$s/audit-tdcii-v193-step065a-spatial-gram.py" \
    --source "$bank/path-$side" --label "$label" --out "$work/gram-$side" \
    --registration "$p/spatial-gram-registration.json"
done
```

加载执行平台实际产生的已知答案和 Gram 收据。更新运行注册中的收据哈希，验证所有 14 个数据分带 SHA 与原归档相同。

```bash
for mode in priority complete; do
  python "$s/replay-tdcii-v193-step065a-direct-rays.py" --mode "$mode" \
    --known-answer --out "$work/$mode-known.json"
done
python - "$e" "$work" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

evidence, work = map(Path, sys.argv[1:])

def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

pins = {}
for side in "ab":
    recovered = work / f"gram-{side}" / "receipt.json"
    old = json.loads((evidence / f"recovered-gram-{side}.json").read_text())
    new = json.loads(recovered.read_text())
    assert old["bands"] == new["bands"]
    pins[side.upper()] = digest(recovered)

for mode, template in (("priority", "priority-registration.json"),
                       ("complete", "complete-registration-v2.json")):
    registration = json.loads((evidence / template).read_text())
    known = work / f"{mode}-known.json"
    registration["gram_receipt_sha256"] = pins
    registration["known_answer_sha256"] = digest(known)
    with (work / f"{mode}-registration.json").open("x") as stream:
        json.dump(registration, stream, indent=2, allow_nan=False)
        stream.write("\n")
PY
runner="$s/replay-tdcii-v193-step065a-direct-rays.py"
common=(--source "$bank/path-a" --reference "$bank/path-b" \
        --gram-a "$work/gram-a" --gram-b "$work/gram-b")
python "$runner" "${common[@]}" --ordinal 12 --mode priority --side A \
  --registration "$work/priority-registration.json" \
  --known-answer-receipt "$work/priority-known.json" --out "$work/priority-a-012-A.json"
for ordinal in 010 012 013 040; do
  python "$runner" "${common[@]}" --ordinal "$((10#$ordinal))" \
    --registration "$work/complete-registration.json" \
    --known-answer-receipt "$work/complete-known.json" --out "$work/ray-a-$ordinal.json"
done
```

直接核查 Git 收据时，使用以下命令复算分母、误差预算、历史弱坐标及准入决策。复算决策不需要传输原始源库。原始执行用 Bash。

```bash
(cd "$e" && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c "$e/code-SHA256SUMS"
python "$s/certify-tdcii-v193-step065a-coordinate-underflow.py" \
  --out "$work/coordinate-underflow.json" "$e"/ray-a-{010,012,013,040}.json
cmp "$work/coordinate-underflow.json" "$e/coordinate-underflow.json"
python "$s/verify-tdcii-v193-step065a-ray-recovery.py" \
  --registration "$e/complete-registration-v2.json" --runner "$runner" \
  --known-answer "$e/complete-known-v2.json" \
  --gram-a "$e/recovered-gram-a.json" --gram-b "$e/recovered-gram-b.json" \
  --priority-receipt "$e/priority-a-012-A.json" \
  --priority-registration "$e/priority-registration.json" \
  --priority-known-answer "$e/projected-priority-known.json" \
  --coordinate-underflow "$e/coordinate-underflow.json" \
  --out "$work/decision.json" "$e"/ray-a-{010,012,013,040}.json
cmp "$work/decision.json" "$e/decision.json"
```

额外对照可复核 a-012 的两种计算实现。

```bash
python "$s/verify-tdcii-v193-step065a-original-ray-control.py" \
  --original "$e/direct-original-a-012.json" --fast "$e/ray-a-012.json" \
  --registration "$e/direct-recovery-registration.json" --known "$e/direct-known-answer.json" \
  --runner "$s/audit-tdcii-v193-step065a-endpoint-cholesky.py" \
  --out "$work/original-a-012-control.json"
cmp "$work/original-a-012-control.json" "$e/original-a-012-control.json"
```
