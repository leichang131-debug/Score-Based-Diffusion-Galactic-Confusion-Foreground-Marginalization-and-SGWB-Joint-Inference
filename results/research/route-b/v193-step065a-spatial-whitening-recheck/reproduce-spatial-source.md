## 空间节点、逐源系数与分带复算

从仓库根目录运行，使用 Triangle-GB Python 3.11 环境、现有数据入口、clang 和单线程 BLAS。设置 `PYTHONPATH` 让 Python 能导入 `src` 与 `external/triangle-simulator`，并确认已登记的两套精确延迟源库可读。用空的工作目录保留本地批次与中间文件。

```bash
work="$(mktemp -d /tmp/tdcii-spatial.XXXXXXXX)"
r=scripts/research/route-b
bank=data/processed/tdcii/v193-065a-precise-delay-reference
plan=configs/research/route-b/v193-step065a/spatial-whitening-recheck.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1

python "$r/rebuild-tdcii-v193-step065a-precise-spatial.py" \
  --bank-a "$bank/path-a" --bank-b "$bank/path-b" --out "$work/nodes-only" --nodes-only
python - "$plan" "$work" <<'PY'
import json
from pathlib import Path
import sys
plan = json.loads(Path(sys.argv[1]).read_text())["spatial_render"]
replacement = sorted(r["ordinal"] for r in plan["replacement_rows"])
for i, control in enumerate(plan["matched_control_ordinals"]):
    ordinals = sorted([*replacement[i::6], control])
    (Path(sys.argv[2]) / f"ordinals-{i}").write_text(" ".join(map(str, ordinals)) + "\n")
PY
for i in 0 1 2 3 4 5; do
  read -r -a ordinals < "$work/ordinals-$i"
  python "$r/rebuild-tdcii-v193-step065a-precise-spatial.py" \
    --bank-a "$bank/path-a" --bank-b "$bank/path-b" --out "$work/job-$i" \
    --ordinals "${ordinals[@]}"
done
mkdir "$work/evidence"
python "$r/build-tdcii-v193-step065a-spatial-controlled-banks.py" \
  --partitions "$work"/job-* --left "$bank/path-a" --right "$bank/path-b" \
  --renderer "$r/rebuild-tdcii-v193-step065a-precise-spatial.py" \
  --out "$work" --receipts "$work/evidence"
python "$r/summarize-tdcii-v193-step065a-spatial-source-audit.py" \
  --partition-parent "$work" --spatial-banks "$work/bank-a" "$work/bank-b" \
  --precise-delay-banks "$bank/path-a" "$bank/path-b" --out "$work/physical-summary.json"
```

使用 Bash 执行上面的分区命令。报告中的六路渲染彼此独立，可按资源预算并行运行。分区注册的内核 SHA-256 可能因编译路径或平台变化而变化，原仓库保留冻结源码哈希与实际运行的注册记录。独立合成验收在 macOS 运行如下，Linux 将本机库后缀替换为 `.so`。

```bash
python "$r/verify-tdcii-v193-step065a-precise-spatial-synthetic.py" \
  --library "$work/job-0/tdcii_precise_spatial_finite_arm.dylib" \
  --out "$work/spatial-synthetic.json"
```
