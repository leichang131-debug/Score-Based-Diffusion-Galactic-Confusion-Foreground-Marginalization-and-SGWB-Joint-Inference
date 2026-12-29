# a-005 全带验收与 A800 双组排期

a-005 于北京时间 12 月 29 日 20:27:08 完成并通过。冻结标准下，4,740 个对角项、11,231,430 个严格混合项、全源双迹、24 个模型端点和 12 项独立模型交叉收缩均通过。六个方向端点的最大白化误差上界为 $2.6152\times10^{-12}$，原分项预算为 $2\times10^{-11}$，原总门槛为 $10^{-10}$。

A800 三阶段实耗 7,621.75 秒。白化耗时 539.06 秒，收缩耗时 1,636.88 秒，全带四阶耗时 5,445.81 秒。源端独立审计复核了 a-005 的 46 个登记工件并重新计算验收结果。本机使用同一冻结验收器复核回传的阶段记录、终态、预算及 SHA-256 清单。完整二进制工件由服务器运行目录保管。

源端快照的冻结分母为 52 个中心，6 个通过、2 个失败、2 个在跑、42 个未开始。北京时间 20:28，第 0 组的 a-010 已完成白化和收缩，全带四阶推进到 450/720 批。第 1 组进入 a-007 的白化。按各自线程设置下的实测计时估计冷启动和缓存成本，较慢的第 1 组约需 44 小时。中心估计为 12 月 31 日 16:25，按已观测快慢两档估计约为当天 12:00 至 20:49。该区间用于排期，另计最终独立复核与传输。

a-004 和 a-008 保持原失败判定。原始源库 SHA-256 失败记录保留。开发 B 和确认 A/B 继续封存。原 LC5.9 和 P6.6.6 长链继续暂停。

[独立审计](origin-independent-audit.json) · [本机复核](snapshot-after-a-005-local-replay.json) · [终态收据](a-005-terminal-receipt.json) · [验收分项、耗时及排期](a-005-issued-status.json)

压缩包 SHA-256 为 `3071d76e890fd86ac10d76a5ae2da3ab1b7fec0555ec188348a432290d9b01bf`。在仓库根目录运行下列命令复核。

```sh
evidence=results/research/route-b/v193-step065a-formal-execution/a800-handoff/a-005-final-evidence
tmpdir_065a=$(mktemp -d)
tar -xzf "$evidence/snapshot-after-a-005.tar.gz" -C "$tmpdir_065a"
python scripts/research/route-b/audit-tdcii-v193-step065a-live-snapshot.py replay \
  --plan configs/research/route-b/v193-step065a/formal-executor.json \
  --pilot results/research/route-b/v193-step065a-formal-execution/control-checkpoint/pilot \
  --pilot-compact --bundle "$tmpdir_065a/snapshot-after-a-005"
```
