# 复算入口

在仓库根目录启用 Triangle-GB Python 3.11 和单线程 BLAS。将已有精确源库位置赋给 `bank`。旧 Gram 可以从[上一轮复算说明](../v193-step065a-direct-ray-recovery/reproduce.md)重新生成。旧派生份的重生成可能改变本机编译记录和耗时字段，本轮冻结比较使用归档收据所指定的相同数据包。

```bash
r=scripts/research/route-b
e=results/research/route-b/v193-step065a-legacy-fine-gram
work=$(mktemp -d)
bank=/Users/leichang/Documents/Codex/tdcii-spatial-065a
old=/private/tmp/ray-recover/gram-a
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="src:$r:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
triangle="$r/audit-tdcii-v193-step065a-triangle-matched-replay.py"
for run in first second; do
  python "$triangle" --bank "$bank" --registration "$e/triangle-replay-registration.json" \
    --out "$work/$run.json" --payload-dir "$work/$run-payloads"
  python "$r/verify-tdcii-v193-step065a-legacy-controls.py" --spatial-bank-root "$bank" \
    --triangle-replay "$work/$run.json" --triangle-registration "$e/triangle-replay-registration.json" \
    --triangle-runner "$triangle" --triangle-payloads "$work/$run-payloads" \
    --out "$work/$run-independent.json"
done
python "$r/persist-tdcii-v193-step065a-triangle-witnesses.py" \
  --registration "$e/triangle-replay-registration.json" --first "$work/first.json" \
  --second "$work/second.json" --first-payloads "$work/first-payloads" \
  --second-payloads "$work/second-payloads" --local-dir "$work/witnesses" --out "$work/durable.json"
python "$r/verify-tdcii-v193-step065a-triangle-repeat.py" --first "$work/first.json" \
  --second "$work/second.json" --first-independent "$work/first-independent.json" \
  --second-independent "$work/second-independent.json" --durable "$work/durable.json" \
  --durable-dir "$work/witnesses" --out "$work/independent-repeat.json"

fine="$r/audit-tdcii-v193-step065a-fine-gram.py"
python "$fine" --known-answer --out "$work/fine-known"
python "$fine" --freeze --source "$bank/path-a" --previous "$old" \
  --known-answer-receipt "$work/fine-known/receipt.json" --out "$work/fine-registration.json"
python "$fine" --source "$bank/path-a" --previous "$old" --registration "$work/fine-registration.json" \
  --known-answer-receipt "$work/fine-known/receipt.json" --out "$work/fine"
cells="$r/verify-tdcii-v193-step065a-fine-gram-cells.py"
python "$cells" --freeze --source "$bank/path-a" --old "$old" --fine "$work/fine" \
  --out "$work/cells-registration.json"
python "$cells" --source "$bank/path-a" --old "$old" --fine "$work/fine" \
  --registration "$work/cells-registration.json" --out "$work/fine-cells.json"
```

重建实际物理方向收据时，从 `endpoint-registration.json` 的模板更新三个哈希，分别绑定本次精细 Gram 的收据、登记文件和已知答案收据。可执行程序会验证保留阈值、原数据、现用因子与原 Gram 复跑结果。

```bash
python - "$e" "$work" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

evidence, root = map(Path, sys.argv[1:])

def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()

record = json.loads((evidence / "endpoint-registration.json").read_text())
for field, name in (
    ("fine_gram_receipt_sha256", "fine/receipt.json"),
    ("fine_gram_registration_sha256", "fine-registration.json"),
    ("fine_gram_known_answer_sha256", "fine-known/receipt.json"),
):
    record[field] = sha(root / name)
with (root / "endpoint-registration.json").open("x") as file:
    json.dump(record, file, indent=2, allow_nan=False)
    file.write("\n")
PY
python "$r/replay-tdcii-v193-step065a-fine-gram-direction.py" --source "$bank/path-a" \
  --old-gram "$old" --fine-gram "$work/fine" --registration "$work/endpoint-registration.json" \
  --fine-registration "$work/fine-registration.json" \
  --fine-known-answer "$work/fine-known/receipt.json" --out "$work/fine-direction.json"
```

可直接用 Git 收据重新生成准入裁决。

```bash
(cd "$e" && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c "$e/code-SHA256SUMS"
python "$r/verify-tdcii-v193-step065a-legacy-fine-gram.py" --evidence "$e" \
  --out "$work/decision.json"
cmp "$e/decision.json" "$work/decision.json"
```
