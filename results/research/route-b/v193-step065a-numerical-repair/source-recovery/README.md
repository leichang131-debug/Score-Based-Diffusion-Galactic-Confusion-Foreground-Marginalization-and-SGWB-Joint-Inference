# TDC II 06.5a · 原始源库恢复记录

已从五套本机重建中恢复 606/720 个源系数批次、3/7 个协方差分带和原始源 ID 文件。每个文件先与 06.3 归档清单逐一对照 SHA-256，复制到持久数据目录后重新计算指纹。独立遍历再次核对了落盘的 610 个文件。尚缺 114 个系数批次以及 `foreground-00.npy`、`foreground-01.npy`、`foreground-02.npy`、`foreground-05.npy`。[逐文件恢复清单](recovery-inventory.json)

A800 的 TCP 连接建立成功，但远端在返回 SSH 版本标识和认证前关闭连接。现有控制套接字缺失。后续已在用户登录的 A800 会话中对七处目录进行文件名搜索，用户确认无匹配。Codex 直接连接仍在 SSH 握手前期关闭。此次复查未发现可恢复的新增文件。[A800 复查收据](a800-recheck.json)本机查到了 06.3 的归档清单，最初生成实体文件的临时源库目录已不存在。[连接复核与裁决](decision.json)

已验证的载荷保存在 `data/processed/tdcii/v193-065a-original-source-recovery/`。恢复目录只有在 720 个系数批次、7 个协方差分带以及源 ID 文件全部匹配后才会写入正式清单。可在仓库根目录把找到的原始备份加入恢复命令。每次复查请使用新的收据文件名。

```bash
S=scripts/research/route-b
python "$S/recover-tdcii-v193-step065a-source-bank.py" \
  --candidate "$BACKUP" \
  --destination data/processed/tdcii/v193-065a-original-source-recovery \
  --out "$RECOVERY_RECEIPT"
```

正式复算为 0/52。逐轴权重校准、扩秩及 06.5b 仍待准入。开发 B 和两次确认流封存，原 LC5.9 正式采样和 P6.6.6 长链均暂停。
