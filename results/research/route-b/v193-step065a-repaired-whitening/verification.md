可用纯 Python 独立核验收据，无需载入数百 MB 的物理数组。

~~~sh
p=configs/research/route-b/v193-step065a/repaired-whitening.json
s=scripts/research/route-b
r=results/research/route-b/v193-step065a-repaired-whitening
python3 "$s/verify-tdcii-v193-step065a-repaired-whitening-handoff.py" \
  --protocol "$p" --priority "$r/priority/receipt.json" \
  --priority-independent "$r/priority/independent-verification.json" \
  --historical "$r/historical-admission.json" --controls "$r/controls" \
  --allow-partial --verify-report "$r/handoff.json"
(cd "$r" && shasum -a 256 -c SHA256SUMS)
shasum -a 256 -c "$r/code-SHA256SUMS"
~~~

四个中心的源库实际上在原历史范围里属于确定性重建输入。这里的解析证书按原已登记的端点族计算数值误差上界，并不生成新的观测，也不参与任何推断。
