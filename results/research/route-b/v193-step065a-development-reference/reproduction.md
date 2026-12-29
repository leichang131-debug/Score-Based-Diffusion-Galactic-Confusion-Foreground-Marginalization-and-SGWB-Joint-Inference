# 06.5a 基准复验命令

从仓库根目录运行。使用已验收的 Triangle、NumPy、SciPy、mpmath 环境。令 `FIRST` 指向原首套重放，`SECOND` 指向次套重放，`LOCAL` 指向持久可写目录，`REFERENCE_SHEETS` 指向上次四中心的逐坐标矩阵。大数组留在本地，公开收据绑定它们的摘要。

```bash
export PYTHONPATH="src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=scripts/research/route-b
E=results/research/route-b/v193-step065a-development-reference
P=configs/research/route-b/v193-step065a/development-reference.json
W=results/research/route-b/v193-step065a-forward-coordinate-completion/whitening/protocol.json

python "$S/stage-tdcii-v193-step065a-development-reference.py" --protocol "$P" \
    --source "$FIRST" --primary "$LOCAL/primary" --backup "$LOCAL/backup" --out "$LOCAL/custody.json"
python "$S/stage-tdcii-v193-step065a-development-reference.py" --protocol "$P" \
    --source "$FIRST" --primary "$LOCAL/primary" --backup "$LOCAL/backup" --verify-only --out "$LOCAL/custody-recheck.json"
cmp "$LOCAL/custody.json" "$LOCAL/custody-recheck.json"

python "$S/verify-tdcii-v193-step065a-new-baseline-gram.py" --protocol "$P" \
    --registration "$E/gram-registration.json" --bank "$LOCAL/primary" \
    --out "$LOCAL/independent-gram" --receipt "$LOCAL/gram-receipt.json"
python "$S/verify-tdcii-v193-step065a-new-baseline-gram-zero-support.py" --bank "$LOCAL/primary" \
    --recomputed "$LOCAL/independent-gram" --receipt "$LOCAL/gram-receipt.json" \
    --out "$LOCAL/gram-structural-support.json"
```

下列命令使用共同的精细 Gram 协方差。旧工具读取 `first` 和 `second` 作为源库清单校验入口。编译及数值执行只使用预登记的 A 路径。先执行 a-012，再复算 a-010、a-013、a-040。执行记录采用原对角均衡，见 [尺度勘误](scale-clarification.json)。

```bash
ln -s "$LOCAL/primary" "$LOCAL/first"
ln -s "$SECOND" "$LOCAL/second"
center=a-012
scope=priority
# 其余三点使用 scope=control，保留相同 priority 路径。
chart="$LOCAL/charts/$center/A"
d="$LOCAL/whitening/$center/A"
actual="$d/combined"
priority="$LOCAL/whitening/a-012/A/direction/receipt.json"
chart_args=(--ordinal "$((10#${center#*-}))" --side A --source "$LOCAL/first"
            --gram "$LOCAL/first/fine" --out "$chart")
python "$S/build-tdcii-v193-step065a-triangle-forward-repaired-chart.py" freeze "${chart_args[@]}"
python "$S/build-tdcii-v193-step065a-triangle-forward-repaired-chart.py" run "${chart_args[@]}"
common=(--banks "$LOCAL" --protocol "$W" --center "$center" --bank A --scope "$scope" --priority "$priority")
for operation in freeze-direction run-direction; do
    python "$S/verify-tdcii-v193-step065a-forward-whitening.py" --mode "$operation" "${common[@]}" --out "$d/direction"
done
for operation in freeze-inverse run-inverse; do
    python "$S/verify-tdcii-v193-step065a-forward-whitening.py" --mode "$operation" "${common[@]}" \
        --target combined --directions "$d/direction" --out "$actual/inverse"
done

mkdir -p "$LOCAL/cells/$center"
cells=(--protocol "$P" --parent-protocol "$W" --source "$LOCAL/primary" --chart "$chart/chart"
       --factor "$chart/factor/receipt.json" --inverse "$actual/inverse"
       --reference-sheet "$REFERENCE_SHEETS/$center/A" --center "$center"
       --out "$LOCAL/cells/$center/coordinates.json")
python "$S/verify-tdcii-v193-step065a-canonical-cells.py" "${cells[@]}" --register
python "$S/verify-tdcii-v193-step065a-canonical-cells.py" "${cells[@]}"

for operation in freeze run; do
    python "$S/verify-tdcii-v193-step065a-canonical-fixed-y-d.py" "$operation" --center "$center" \
        --protocol "$P" --chart-root "$chart" --inverse-root "$actual/inverse" \
        --out "$LOCAL/canaries/$center"
done
```

六模型端点使用[原全源收缩复现命令](../v193-step065a-forward-coordinate-completion/reproduction-commands.md)中的解析界、实际收缩和独立核对部分。该协议使用 `combined` 目标，沿用原白化和算术额度，另对六模型的 $q$ 正尺度做独立复算。上述命令的输出目录必须新建，或执行保留原注册的已登记续验。

## 逐坐标高精度回退

保留初始协议和初始逐坐标收据。在同一中心的协方差、因子、逆、旧首重放矩阵和源系数上，回退代码将投影的首两个 20 位分量分开精确累加，再统一处理较小余项。白化项采用正值乘积的上界，原算术、白化和总门槛保持。回退登记和输出使用另一个目录，不覆盖初始结果。

~~~bash
mkdir -p "$LOCAL/cells-tight/$center"
tight=(--protocol "$P" --parent-protocol "$W" --source "$LOCAL/primary" --chart "$chart/chart"
       --factor "$chart/factor/receipt.json" --inverse "$actual/inverse"
       --reference-sheet "$REFERENCE_SHEETS/$center/A" --center "$center"
       --out "$LOCAL/cells-tight/$center/coordinates.json")
python "$S/verify-tdcii-v193-step065a-canonical-cells-tight.py" "${tight[@]}" --register
python "$S/verify-tdcii-v193-step065a-canonical-cells-tight.py" "${tight[@]}"
~~~

发布目录中回退记录位于 `canaries/<center>/coordinates-tight`；原验收程序逐一重核各自的实施校验值和通过分母。
