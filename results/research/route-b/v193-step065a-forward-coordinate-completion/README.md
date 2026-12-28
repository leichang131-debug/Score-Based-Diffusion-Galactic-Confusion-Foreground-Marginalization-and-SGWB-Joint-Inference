# 06.5a 四个 Triangle forward 控制中心的条件数值凭证

基于两次重建的 Triangle forward 源库，冻结验收新增 252 项，保留 132 项历史条件数值通过。独立复算已确认 384/384 条件数值通过。[冻结清单](../../../../configs/research/route-b/v193-step065a/forward-coordinate-completion.json) · [条件数值验收](conditional-384-handoff.json)

初始解析白化界在 a-040/A 的 factor_only 目标中有三项混合端点高于 $2\times10^{-11}$。用同一因子、相同源库及全部 720 批的独立四相位收缩得到较紧的上界，三项均通过。保留原解析收据和修复前判定。[解析审计](analytic-complete-with-initial-overruns.json) · [实测对照](measured-vs-analytic/a-040-A-factor_only-audit.json)

补充的逐坐标矩阵复算按相同门槛独立留档。历史源误差仍缺符合 $4\times10^{-11}$ 门槛的上界。原完整历史流 SHA-256 失败及四个控制中心历史逐点结果保留，52 个中心未启动。各保留流、原 LC5.9 正式采样和 P6.6.6 长链继续暂停。[历史源误差审核](source/historical-source-budget-method.md) · [复现命令](reproduction-commands.md)
