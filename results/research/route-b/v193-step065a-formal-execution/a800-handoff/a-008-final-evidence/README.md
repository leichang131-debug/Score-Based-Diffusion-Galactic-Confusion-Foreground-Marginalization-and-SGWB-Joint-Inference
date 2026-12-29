# a-008 全带终态与 A800 双组证据

a-008 的 720 个系数批次及全带四阶复算于北京时间 19:05:09 完成。全部 4,740 个对角项、11,231,430 个严格混合项、全源双迹和 12 项独立模型交叉收缩通过。六个方向端点的白化上界超过 $2\times10^{-11}$ 分项预算，最大为 $2.4749285685\times10^{-11}$。24 个模型端点有 18 个通过。总相对误差门槛维持 $10^{-10}$，该中心判定为失败。

A800 三阶段实耗 6,288.30 秒，其中白化 476.20 秒、收缩 1,564.72 秒、全带四阶 4,247.39 秒。迁移前本机已中断的 109.67 秒单列。原审计器在 A800 重哈希 a-008 的全部 46 个已登记工件，本机从压缩包独立复算公开阶段记录和数值判定。完整二进制工件仍由运行目录保管。

两组冻结分母 52 个，独立快照记录 5 个通过、2 个失败、2 个在跑、43 个未开始。19:11:08 的服务器日志中，第 0 组已进入 a-010，第 1 组 a-005 在全带阶段记录至 180/720 批。以 a-003 首个 A800 完整收据及 a-008 冷启动作实测锚点，较慢组计算仍需约 40.5–41.1 小时，排期中点约为北京时间 12 月 31 日 11:59。36–47 小时是受参数中心、缓存和并行速度影响的计划范围，另计最终独立审计和传输。

[服务器独立审计](origin-independent-audit.json) · [本机独立复核](a-008-local-compact-replay.json) · [验收分项、耗时及排期](a-008-issued-status.json)

从仓库根目录解压后，可用原验收器复算快照。压缩包 SHA-256 为 `f9f6cb639abe4edd50078d551417e94594dd1b9c7c2ff9cc0468e082aebff9bf`。

```sh
evidence=results/research/route-b/v193-step065a-formal-execution/a800-handoff/a-008-final-evidence
tmpdir_065a=$(mktemp -d)
tar -xzf "$evidence/snapshot-with-a008.tar.gz" -C "$tmpdir_065a"
python scripts/research/route-b/audit-tdcii-v193-step065a-live-snapshot.py replay \
  --plan configs/research/route-b/v193-step065a/formal-executor.json \
  --pilot results/research/route-b/v193-step065a-formal-execution/control-checkpoint/pilot \
  --pilot-compact --bundle "$tmpdir_065a/snapshot-with-a008"
```
