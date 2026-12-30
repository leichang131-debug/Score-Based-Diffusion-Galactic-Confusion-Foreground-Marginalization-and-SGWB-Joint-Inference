# 12 月 30 日 A800 开发 A 独立复核与排期

两组冻结分母为 52 个中心。北京时间 08:41 实时报表记录 17 通过、3 失败、2 在跑、30 未启动。第 0 组 a-024 已到全带四阶 360/720 批，第 1 组 a-017 已到 630/720 批。

相比上一次已归档的 a-005 截点，12 个中心得到终态，其中 11 个通过、1 个失败。a-010 和 a-007 各自通过全部 4,740 个对角、11,231,430 个严格混合坐标、全源双迹、24 个模型端点和 12 项独立交叉收缩。a-010 于北京时间 12 月 29 日 21:20 完成，三阶段用时 8,090.95 秒，四阶阶段用时 6,570.62 秒。a-007 于 23:20 完成，三阶段用时 10,381.09 秒，四阶阶段用时 6,873.14 秒。

a-022 按原规则判为失败。全部坐标项、全源双迹和独立交叉收缩通过，六个方向端点的白化误差上界超过原 $2\times10^{-11}$ 白化预算，最大为 $2.905\times10^{-11}$。原 $10^{-10}$ 总门槛、a-004 和 a-008 的原收据及原始源库 SHA-256 失败记录均保留。开发 B 和确认 A/B 继续封存。原 LC5.9 和 P6.6.6 长链继续暂停。

A800 独立审计重哈希各已登记二进制工件，并独立复算科学判定。回传压缩包按 SHA-256 校验，本机使用冻结验收器重算阶段记录、终态和分项结果，判定一致。二进制工件由 A800 运行目录保管。每个新增中心的各阶段实测、验收数值和终态哈希见汇总。

排期使用每组最近三个完整冷启动中心的阶段实测，另计待启用的缓存和在跑中心尾段。第 1 组为较慢组，预计还需约 34.4 小时，中心估计为北京时间 12 月 31 日 19:06。快慢情景约为当天 13:48–22:29，最终独立复核及回传另计。

[逐中心验收、计时和排期](snapshot-20261230-morning-summary.json) · [A800 独立审计](origin-independent-audit.json) · [本机复核](snapshot-20261230-morning-local-replay.json) · [a-007 原始收据](terminal-receipts/a-007.json) · [a-022 失败收据](terminal-receipts/a-022.json)

压缩包 SHA-256 为 `27339aa457082f51f667718d98241ee0077c545999f95f43bcfb8ee92ec9f7bf`。在仓库根目录运行以下命令可复核证据。

```sh
evidence=results/research/route-b/v193-step065a-formal-execution/a800-handoff/20261230-morning-evidence
tmpdir_065a=$(mktemp -d)
tar -xzf "$evidence/snapshot-20261230-morning.tar.gz" -C "$tmpdir_065a"
python scripts/research/route-b/audit-tdcii-v193-step065a-live-snapshot.py replay \
  --plan configs/research/route-b/v193-step065a/formal-executor.json \
  --pilot results/research/route-b/v193-step065a-formal-execution/control-checkpoint/pilot \
  --pilot-compact --bundle "$tmpdir_065a/snapshot-20261230-morning"
```
