# 复算命令

在仓库根目录使用 Python 3.11 和 NumPy 1.26.4。目录内的快照只携带已提交阶段的文本文件与工件指纹。八个新增终态及两个重点中心的原件重算另有收据。

~~~sh
set -e
S=scripts/research/route-b
E=results/research/route-b/v194-step065a-joint-whitening-progress/20261230-1527
P=results/research/route-b/v194-step065a-joint-whitening-followup
scratch_065a=$(mktemp -d)
tar -xzf "$E/status.tar.gz" -C "$scratch_065a"
python3.11 -B "$S/audit-tdcii-v194-step065a-compact-status.py" replay \
  --bundle "$scratch_065a/status" --out "$scratch_065a/latest-status.json"
cmp "$E/latest-status.json" "$scratch_065a/latest-status.json"
mkdir "$scratch_065a/local-replays"
for center in a-008 a-022
do
  cp -R "$P/original-replays/$center/local-replays/$center" "$scratch_065a/local-replays/"
done
python3.11 -B "$S/merge-tdcii-v194-step065a-archive-proofs.py" \
  --status "$scratch_065a/status/status-capture.json" --registration "$P/compact-registration.json" \
  --outputs "$P/original-replays" --out "$scratch_065a/matrix-proof.json"
cmp "$E/matrix-proof.json" "$scratch_065a/matrix-proof.json"
python3.11 -B "$S/audit-tdcii-v194-step065a-joint-status.py" \
  --bundle "$scratch_065a/status" --replayed-status "$scratch_065a/latest-status.json" \
  --matrix-proof "$scratch_065a/matrix-proof.json" --local-replays "$scratch_065a/local-replays" \
  --out "$scratch_065a/latest-joint.json"
cmp "$E/latest-joint.json" "$scratch_065a/latest-joint.json"
python3.11 -B "$S/verify-tdcii-v194-step065a-snapshot-prefix.py" \
  --bundle "$scratch_065a/status" --status "$scratch_065a/latest-status.json" \
  --joint "$scratch_065a/latest-joint.json" --origin-rehash "$E/origin-rehash.json" \
  --require-origin a-032 --require-origin a-025 --out "$scratch_065a/snapshot-prefix.json"
cmp "$E/snapshot-prefix.json" "$scratch_065a/snapshot-prefix.json"
~~~

A800 原始工件复核命令如下。令 `PRODUCTION` 指向原生产目录，`SNAPSHOT` 指向同一快照在 A800 上的文本副本。原生产只作输入。输出 JSON 由本机前序快照比对程序逐项验证。发布收据合并了两次对互不重叠的中心集合执行的原件读取。

~~~sh
nice -n 16 ionice -c 3 python3 -B "$S/verify-tdcii-v194-step065a-origin-stages.py" \
  --production "$PRODUCTION" --snapshot "$SNAPSHOT" \
  --center a-032 --center a-025 --center a-017 --center a-019 \
  --center a-021 --center a-023 --center a-024 --center a-026 --center a-028 --center a-030
~~~
