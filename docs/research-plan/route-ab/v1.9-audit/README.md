# 路线 A/B v1.9 的复算依据

数据与程序基线为 [2ae542b7](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/commit/2ae542b7ac1db86568243dd6589f2d989853724d)。这里归档 2026-12-15 的 LC5.9 采样前复核和 12-17 的两天频带投影复核。所有估计均来自既有数据。新增比较属于事后诊断，保留原 LC5.8 和 LC5.9 判定。没有重训、续链或新增确认观测。

## 复算顺序

在包含本目录的仓库根目录执行。使用仓库的 score-sde 环境，启用断言。验证器先核对 [manifest.json](manifest.json) 中 56 个归档脚本、数字表与上游关键输入的 SHA-256。若上游已改版，请在 v1.9 文档发布时的快照复算。

```bash
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu
audit=docs/research-plan/route-ab/v1.9-audit/verify.py
python_score=environments/score-sde/.venv/bin/python
"$python_score" -B "$audit"
```

- **Git 内复算**覆盖两天投影、历史高斯化模型、筛选损失、同矩混合、物理四阶上界、两个短链的训练域诊断、P 第四链末段、LC3 区间与 LC4 网格加法恒等式。对需要本机数据的数值表，仅核对哈希、字段、内部关系及可复算部分。输出中会标出跳过的计算。
- **本机原始观测复算**还需 `runs/research/route-b/tdcii-lc58-confirmation/{probes,chunks}` 与 `runs/route-a/tdcii-p2-handoff/p3-engineering-inputs.npz` 等既有运行输入。核对 40 个分块的收据及数据哈希，再与 19,200 条观测逐行对应。补做完整似然分解、短链端点核验及 P 第四链 1,024 个动作的逐步重放。
- **逐源复算**还需本机 `data/raw` 中 TDC II 源表、轨道、既有护栏档案及 Triangle 环境。只在临时目录重建源表计数、逐源四阶统计与局部 Fisher 表，复算后与本目录对照。自定义 Triangle 导入路径可用 `TRIANGLE_PYTHONPATH` 设置。

```bash
"$python_score" -B "$audit" --local
"$python_score" -B "$audit" --local --triangle-python environments/triangle-gb/.venv/bin/python
```

脚本在数据缺失、哈希不符或数值复算失败时以非零状态退出。复算的 JSON 浮点量默认采用相对容差 $10^{-6}$、绝对容差 $10^{-8}$，原脚本内的专用检查同时生效。这里的容差只用于跨环境复核，原科学门槛保持不变。

## 如何读取证据

| 问题 | 脚本及结果 | 统计含义 |
|---|---|---|
| 每天 395 个频点缩减为 5 个意味着什么 | [recheck.py](recheck.py) · [results.json](results.json) | 同一批 64 条 LC5.4 高斯实现，在单一联合内部中心比较 4,740 与 60 个实坐标。银河、ACC–AST、声波三个方向的得分样本方差比分别为 1.760%、1.951%、2.004%。10,000 次配对自助法区间仅描述该局部量，不能推成全局后验信息比例。 |
| 旧模型及真值锚定 | [kl.py](kl.py) · [kl.json](kl.json) | 对旧 LC3 的均值和协方差统一虚部符号后计算 24 个点的高斯 KL 与方向误差。锚定使用已知中心的反事实变换。旧模型种子 2605683、2605681 与 LC5.9 的权重分开报告。 |
| 学习项增益从何而来 | [compare.py](compare.py) · [compare.json](compare.json) · [tdcii-review-nll.py](tdcii-review-nll.py) · [nll.json](nll.json) | LC3 原 46/48 项等效，补充复验另列 2/2。两批 19,200 和 3,200 条观测的哈希互斥。LC4 共 14,770 个节点。增益只使用原 19,200 条，按生成参数处的每条 60 维观测计算自然对数密度差，四中心等权，标准误以固定中心为条件。 |
| 高阶统计是否匹配 | [tdcii-review-physical.py](tdcii-review-physical.py) · [源数](physical-sources.json) · [汇总](physical-summary.tsv) · [各轴](physical-modes.tsv) · [混合项](physical-mixed.tsv) · [Fisher](physical-fisher.tsv) | 两天等臂五频点下，护栏内 218,547 条源记录中有 126,308 条进入五频点响应支持并集。白化后在固定 DCT 基中计算四阶累积量。480 行单轴统计、7,080 行跨轴统计、12 行局部 Fisher 诊断。源数按并集去重，不得把频点计数相加。 |
| 提议与外推 | [tdcii-review-pilot.py](tdcii-review-pilot.py) · [pilot.json](pilot.json) | 读取 P 原短链与 G 重试短链。P 第四链在第 443 步后，581 步内全局提议接受 0/289，局部接受 109/292。重放采用相同历史状态、候选及均匀数，替代模型只做单步比较。40 个训练中心的逐轴包围盒用于识别外推风险，无法据此估计后验覆盖率。 |

### 两项关键判读

1. 在原 P 队列上，A-matched 对 A-original、稠密高斯对 A-matched 的平均对数密度增量分别约为 $+0.05925$ 和 $+7.08590$ nat。固定收缩系数 $0.50$ 后，两个训练种子 261267571 和 261267572 对稠密高斯的增量分别为 $-0.00103$ 和 $-0.00229$ nat。比较统计量是已知生成点处的对数密度，不能用作 Bayes factor、独立优效确认或后验误差。
2. 同一白矮双星的相位在两天与全部频点间共享。设源 $s$ 在白化轴 $i$ 的方差为 $v_{si}$，两轴协方差为 $c_{sij}$。固定目录、源间独立均匀相位时，$\kappa_{iiii}=-\tfrac32\sum_s v_{si}^2$，$\kappa_{iijj}=-\tfrac12\sum_s(v_{si}v_{sj}+2c_{sij}^2)$。当前候选仅八个活跃轴有 $-2\lambda\delta_i^4$ 的单轴累积量，异轴混合项为零。八组中心与种子组合中，前八轴的四阶误差范数均高于高斯参考。该诊断局限于当前基、参数点和频带，不能据此推断所有得分模型的能力。
