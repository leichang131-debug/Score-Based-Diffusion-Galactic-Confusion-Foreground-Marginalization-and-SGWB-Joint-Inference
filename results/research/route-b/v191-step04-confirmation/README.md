# v1.9.1 · 第 04 项独立似然确认

**第 04 项通过，具备第 05 项准入条件。** 第 05 项尚未启动。LC5.9 正式采样与原 P6.6.6 长链继续暂停。[冻结协议](../../../../configs/research/route-b/protocol-04.md) · [独立复算](independent-verification.json) · [准入裁决](decision.json)

物理目标为两天等臂 XYZ2、每天五个频点、60 实维和原十参数先验。沿用两套冻结权重与 126,308 个逐源响应。固定锚点沿用原坐标，所有正式观测重新生成。两套专用同矩混合权重和物理权重分别验收。

| 阶段 | 裁决 | 证据 |
| --- | --- | --- |
| LC5.7 风险复筛 | 通过 | [主收据](risk-receipt.json) |
| LC1 数值与端点 | 通过 | [主收据](lc1-receipt.json) |
| LC2 同坐标已知答案 | 通过 | [主收据](lc2-receipt.json) |
| LC3 平均参数得分 | 通过 | [主收据](lc3-receipt.json) |
| LC4 同观测网格 | 通过 | [主收据](lc4-receipt.json) |

## LC5.7 风险复筛

每中心 32 对 G/P，三项上界使用单侧 0.05/24 的整中心百分位区间。非劣界依次为 0.25、0.01、0.01。比较以全协方差稠密高斯 D 为参考。

| 分层 | 中心数 | P ACC–AST 得分平方风险差 | P 每维 NLL 差 | G 每维 NLL 差 |
| --- | ---: | ---: | ---: | ---: |
| broad | 512 | 0.000992359 | 2.45919e-06 | 2.83046e-06 |
| low_acc_only | 256 | 0.0188596 | 1.52891e-05 | 2.72233e-05 |
| high_shallow_ast_only | 256 | 0.010154 | 1.44491e-06 | 1.07761e-06 |
| acc_ast_overlap | 256 | 0.0520991 | 5.95926e-06 | 7.82546e-06 |

同矩混合使用 64 个新中心，每中心 16 次实现。专用两套权重的 RMSE 为 0.0158175 / 0.0158595 nat，零修正同批 RMSE 为 0.0606585 nat，允许上限为 0.042461 nat。

## 数值与似然归因

LC1 用 1,084 个观测、种子与参数点组合核对概率流。生产与严格概率流的最大参数对误差为 7.41238e-11 nat，精确端点最大敏感性为 4.54747e-13 nat。 [B2 归一化与端点复核图](B2-normalization.pdf)

LC2 物理 G 的两个种子 RMSE 为 0.00256899 / 0.00256081 nat，上限为 0.133235 nat。第二批同矩混合的双种子 RMSE 为 0.0174773 / 0.0175303 nat，当批门槛为 0.0492305 nat。

LC3 有 48/48 项通过，最宽含缓冲半宽 0.163692 nat/u，最大绝对均值 0.0823187 nat/u。

LC4 核对 14,770 个观测与参数网格节点组合。网格比较 A-matched、D 和两套 B，拆分二阶协方差与学习修正。探针上二阶修正最大绝对值为 136.79 nat，学习修正最大绝对值为 0.0934196 nat。两个最大值可来自不同观测和节点。 [十参数一维和二维切片](LC4-conditional-grids.pdf)

第 03 项的六阶失配和全频带迁移限制继续适用。第 04 项的似然确认范围为当前 60 实维与登记配置。十参数后验、独立增益和覆盖率另须验收。

## 复算与校验

[SHA-256 清单](SHA256SUMS)覆盖报告、原始证据和分包。在 Triangle Python 环境中从仓库根目录复算。先复制本目录的 JSON 和 NPZ 到临时目录。使用 `scripts/research/route-b/restore-tdcii-pressure-0210.py` 将各观测分包恢复为对应的 `risk-physical.npz` 和 `lc3-physical.npz`。分别还原 02.10 和第 03 项的 `physical.npz`。已封存阶段没有相应分包。

```sh
export PYTHONPATH=src:scripts/research/route-a:external/triangle-simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python_tdcii=${TDCII_PYTHON:-environments/triangle-gb/.venv/bin/python}
"$python_tdcii" -B scripts/research/route-b/run-tdcii-item04.py verify --out "$tdcii_replay" --item03-payload "$tdcii_item03" --pressure-payload "$tdcii_pressure"
"$python_tdcii" -B scripts/research/route-b/run-tdcii-item04.py decide --out "$tdcii_replay" --item03-payload "$tdcii_item03" --pressure-payload "$tdcii_pressure"
```
