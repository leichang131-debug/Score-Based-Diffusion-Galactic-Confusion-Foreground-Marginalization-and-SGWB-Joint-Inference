# 06.5a 条件数值复验命令

沿用上一轮的两套完整源库和高精度因子。令 `BANKS` 指向包含 `first`、`second` 和 `charts` 的工作目录，令 `WHITE` 为用于接收本轮白化及端点收据的目录。由上一轮归档恢复固定 `protocol.json` 和相应各中心的方向收据。公开归档的 JSON 保留输入哈希，稠密协方差、因子、逆和逐坐标矩阵在本地处理。所有命令从仓库根目录、在同一个科研 Python 环境中执行。

```bash
S=scripts/research/route-b
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# 以 a-010/B 的精细 Gram 目标为例
center=a-010
bank=B
target=combined
group="$WHITE/$center/$bank"
chart="$BANKS/charts/$center/$bank"
source="$BANKS/second"
priority="$WHITE/a-012/A/direction/receipt.json"
out="$group/$target"
mkdir -p "$out"

inv=(--banks "$BANKS" --protocol "$WHITE/protocol.json"
     --center "$center" --bank "$bank" --scope control --priority "$priority"
     --target "$target" --directions "$group/direction" --out "$out/inverse")
python "$S/verify-tdcii-v193-step065a-forward-whitening.py" --mode freeze-inverse "${inv[@]}"
python "$S/verify-tdcii-v193-step065a-forward-whitening.py" --mode run-inverse "${inv[@]}"

common=(--protocol "$WHITE/protocol.json" --chart "$chart/chart" --source "$source"
        --dominance "$chart/dominance.json" --target "$target")
proof=("${common[@]}" --factor "$chart/factor/receipt.json" --inverse "$out/inverse/receipt.json"
       --rays "$group/direction/receipt.json")
python "$S/tdcii_v193_step065a_full_proof_tight.py" "${proof[@]}" --freeze "$out/proof-registration.json"
python "$S/tdcii_v193_step065a_full_proof_tight.py" "${proof[@]}" --registration "$out/proof-registration.json" --out "$out/proof.json"
python "$S/tdcii_v193_step065a_arithmetic_proof_weighted.py" --custody-only --source "$source" --out "$group/source-custody.json"
arithmetic=("${proof[@]}" --coordinate-proof "$out/proof.json" --source-audit "$group/source-custody.json")
python "$S/tdcii_v193_step065a_arithmetic_proof_weighted.py" "${arithmetic[@]}" --freeze "$out/arithmetic-registration.json"
python "$S/tdcii_v193_step065a_arithmetic_proof_weighted.py" "${arithmetic[@]}" --registration "$out/arithmetic-registration.json" --out "$out/arithmetic.json"

actual=("${common[@]}" --factor-receipt "$chart/factor/receipt.json" --inverse "$out/inverse")
python "$S/tdcii_v193_step065a_full_contraction_block_split.py" "${actual[@]}" --freeze "$out/actual-registration.json"
python "$S/tdcii_v193_step065a_full_contraction_block_split.py" "${actual[@]}" --registration "$out/actual-registration.json" --out "$out/actual.json"
python "$S/verify-tdcii-v193-step065a-actual-vs-analytic.py" --directory "$out" --protocol "$WHITE/protocol.json" --out "$out/actual-vs-analytic.json"

# 精细 Gram 目标的逐坐标矩阵
python "$S/replay-tdcii-v193-step065a-coordinate-sheet.py" freeze "${actual[@]}" --out "$SHEETS/$center/$bank"
python "$S/replay-tdcii-v193-step065a-coordinate-sheet.py" run "${actual[@]}" --out "$SHEETS/$center/$bank"
python "$S/replay-tdcii-v193-step065a-coordinate-sheet.py" compare --first "$SHEETS/$center/A" --second "$SHEETS/$center/B" --out "$SHEETS/$center/comparison.json"
python "$S/verify-tdcii-v193-step065a-full-coordinate-intervals.py" --sheets "$SHEETS" --whitening "$WHITE" --center "$center" --out "$SHEETS/$center/exact-chart-comparison.json"
```

条件白化的归档审计在相同目录层级读取已登记的 JSON，可无需大型数组重新生成端点判定。所有 `--out` 使用新路径。对已经完成的组直接读取归档凭证。
