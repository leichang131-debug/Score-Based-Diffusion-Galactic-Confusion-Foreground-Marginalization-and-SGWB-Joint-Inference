# 四个冻结控制中心的复跑

从仓库根目录执行，沿用[空间响应复跑](reproduce-spatial-source.md)中已建立的两套诊断源库。正式收据和数据指纹在本目录。新生成的注册必须绑定实际运行的源码、库清单、已知答案、Gram 收据与原协议。低内存主机宜逐中心运行。

```bash
r=scripts/research/route-b
e=results/research/route-b/v193-step065a-spatial-whitening-recheck
p=configs/research/route-b/v193-step065a/spatial-whitening-recheck.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$work/control-rerun"

python "$r/audit-tdcii-v193-step065a-spatial-gram.py" \
  --known-answer --out "$work/gram-known-answer"
python "$r/audit-tdcii-v193-step065a-endpoint-cholesky-moments.py" \
  --known-answer --out "$work/endpoint-moments-known-answer.json"
python - "$work" "$e" "$p" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys
work, evidence, protocol = map(Path, sys.argv[1:])
def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
row = json.loads((evidence / "spatial-gram-registration.json").read_text())
row["protocol_sha256"] = sha(protocol)
row["bank_manifests"] = {
    side.upper(): sha(work / f"bank-{side}" / "source-bank.json") for side in "ab"
}
row["known_answer_sha256"] = sha(work / "gram-known-answer" / "receipt.json")
with (work / "gram-registration.json").open("x") as stream:
    json.dump(row, stream, indent=2, allow_nan=False)
    stream.write("\n")
PY
for side in a b; do
  label=$(printf '%s' "$side" | tr '[:lower:]' '[:upper:]')
  python "$r/audit-tdcii-v193-step065a-spatial-gram.py" \
    --source "$work/bank-$side" --label "$label" --out "$work/gram-$side" \
    --registration "$work/gram-registration.json"
done

python - "$work" "$e" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys
work, evidence = map(Path, sys.argv[1:])
def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
row = json.loads((evidence / "endpoint-moments-v2-registration.json").read_text())
gram = work / "gram-registration.json"
row["gram_registration_sha256"] = sha(gram)
row["bank_manifest_sha256"] = json.loads(gram.read_text())["bank_manifests"]
row["known_answer_sha256"] = sha(work / "endpoint-moments-known-answer.json")
row["gram_receipt_sha256"] = {s.upper(): sha(work / f"gram-{s}/receipt.json") for s in "ab"}
with (work / "endpoint-moments-registration.json").open("x") as stream:
    json.dump(row, stream, indent=2, allow_nan=False)
    stream.write("\n")
PY
pin_a=$(shasum -a 256 "$work/bank-a/source-bank.json" | cut -d ' ' -f 1)
pin_b=$(shasum -a 256 "$work/bank-b/source-bank.json" | cut -d ' ' -f 1)
for n in 10 12 13 40; do
  center=$(printf 'a-%03d' "$n")
  python "$r/run-tdcii-v193-step065a-spatial-canary.py" \
    --source "$work/bank-a" --reference "$work/bank-b" --ordinal "$n" \
    --manifest-sha-a "$pin_a" --manifest-sha-b "$pin_b" \
    --out "$work/control-rerun/canary-$center.json"
  python "$r/audit-tdcii-v193-step065a-endpoint-cholesky-moments.py" \
    --source "$work/bank-a" --reference "$work/bank-b" \
    --gram-a "$work/gram-a" --gram-b "$work/gram-b" --ordinal "$n" \
    --registration "$work/endpoint-moments-registration.json" \
    --known-answer-receipt "$work/endpoint-moments-known-answer.json" \
    --out "$work/control-rerun/endpoint-moments-chol-$center.json"
done
```

直接核查 Git 收据无需下载原始大型数据。两份汇总独立于执行器复核分母和验收门槛。

```bash
python "$r/verify-tdcii-v193-step065a-spatial-whitening.py" \
  --evidence "$e" --out "$work/decision-verified.json"
cmp "$e/decision.json" "$work/decision-verified.json"
python "$r/verify-tdcii-v193-step065a-endpoint-cholesky.py" \
  --variant moments --registration "$e/endpoint-moments-v2-registration.json" \
  --known-answer "$e/endpoint-moments-v2-known-answer.json" \
  --runner "$r/audit-tdcii-v193-step065a-endpoint-cholesky-moments.py" \
  --out "$work/endpoint-moments-verification.json" "$e"/endpoint-moments-chol-a-*.json
(cd "$e" && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c "$e/code-SHA256SUMS"
```
