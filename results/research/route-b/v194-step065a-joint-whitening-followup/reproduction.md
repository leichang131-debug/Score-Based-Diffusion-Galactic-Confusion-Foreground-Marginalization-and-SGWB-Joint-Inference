# 复算命令

在仓库根目录使用 Python 3.11 和 NumPy 1.26.4。下面的本机复算使用已提交的轻量快照及 A800 收据。大型原始矩阵与源库保存在工作目录。

~~~sh
set -e
S=scripts/research/route-b
E=results/research/route-b/v194-step065a-joint-whitening-followup
scratch_065a=$(mktemp -d)
tar -xzf "$E/status.tar.gz" -C "$scratch_065a"
python3.11 -B "$S/audit-tdcii-v194-step065a-compact-status.py" replay \
  --bundle "$scratch_065a/status" --out "$scratch_065a/status.json"
cmp "$scratch_065a/status.json" "$E/latest-status.json"
for center in a-008 a-022
do
  mkdir -p "$scratch_065a/replays/$center"
  cp "$E/original-replays/$center/local-replays/$center/"{receipt,registration}.json "$scratch_065a/replays/$center/"
done
python3.11 -B "$S/merge-tdcii-v194-step065a-archive-proofs.py" \
  --status "$scratch_065a/status/status-capture.json" --registration "$E/compact-registration.json" \
  --outputs "$E/original-replays" --out "$scratch_065a/matrix-proof.json"
cmp "$scratch_065a/matrix-proof.json" "$E/matrix-proof.json"
python3.11 -B "$S/audit-tdcii-v194-step065a-joint-status.py" \
  --bundle "$scratch_065a/status" --replayed-status "$scratch_065a/status.json" \
  --local-replays "$scratch_065a/replays" --matrix-proof "$scratch_065a/matrix-proof.json" \
  --out "$scratch_065a/joint.json"
cmp "$scratch_065a/joint.json" "$E/latest-joint.json"
~~~

用服务器原件重放时，令 `RUN` 指向原 A800 运行目录，`WORK` 指向独立的已创建目录。将 `replay-tdcii-v194-step065a-archived-originals.py`、继承的 `verify-tdcii-v194-step065a-local-matrices.py` 和 `compact-registration.json` 复制到 `WORK`。数值环境、冻结代码及观测表由原启动器提供。

~~~sh
export TDCII_BLAS_THREADS=8
for center in a-008 a-022
do
  nice -n 16 ionice -c 3 bash "$RUN/tools/python-frozen.sh" \
    "$WORK/replay-tdcii-v194-step065a-archived-originals.py" replay \
    --registration "$WORK/compact-registration.json" \
    --registration-sha256 98ed2fe401a1f267a948cc4d8fff0301aae36abd0649f52de73dd893b1c1e9e0 \
    --bank "$RUN/primary" --center "$center" \
    --chart "$RUN/production/worker-0/$center/chart" --out "$WORK/out-$center"
done
~~~

对于已续传的本机矩阵，令 `RECOVERED` 指向包含 `worker-0` 的本机复制目录。核对每份原始工件与归档登记。

~~~sh
python3.11 -B "$S/verify-tdcii-v194-step065a-recovered-matrices.py" \
  --registration "$E/compact-registration.json" --production "$RECOVERED" \
  --out "$scratch_065a/recovered.json"
cmp "$scratch_065a/recovered.json" "$E/local-recovered-matrices.json"
~~~
