# 90 天 TDC II 计算方案的开发复算

本文比较不同计算组织方式。全部测量复用已有观测，或使用合成算子。目标是筛选下一步要开发的求解器。没有修改正式协议、动用保留流或启动新的模型训练与采样。

## 输入和复现

代码以 [e7c9a19f55](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/tree/e7c9a19f55fbc3fc6875ea7fabb1d9fe54f1461e) 为准。在该仓库根目录使用含 NumPy、SciPy、Matplotlib 的 Python 3.11。物理重建还需既有 Triangle、PyCBC、受控源表和 TDC II 轨道等本地输入。大矩阵由本地数据重建，未打包。预留至少 2 GB 临时磁盘及数 GB 内存。将 AUDIT 改成解压目录，python3 指向项目虚拟环境。

```bash
export AUDIT="/path/to/TDCII-CW90-design"
export PYTHONPATH="src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
TMPDATA="$(mktemp -d)"
python3 -B "$AUDIT/likelihood_cuts.py"
python3 -B "$AUDIT/fft90.py"
python3 -B "$AUDIT/build_cov.py" "$TMPDATA/anchor.npy"
python3 -B "$AUDIT/ranks.py" "$TMPDATA/anchor.npy"
python3 -B "$AUDIT/build_far.py" "$TMPDATA/cov"
python3 -B "$AUDIT/likelihood_cuts.py" "$TMPDATA/cov"
python3 -B "$AUDIT/tree.py" "$TMPDATA/cov"
python3 -B "$AUDIT/whitened_tree.py" "$TMPDATA/anchor.npy" "$TMPDATA/cov"
python3 -B "$AUDIT/hann_tree.py" "$TMPDATA/cov"
python3 -B "$AUDIT/plot.py"
```

第一条和第二条计算不需要本地大目录。build_cov.py 和 build_far.py 提取指定提交 v1.9.2-audit/spectral_information.py 的物理构造段。请在可信的对应版本上运行。前者生成两天等臂开发锚点协方差，投影五点与已归档协方差的相对 Frobenius 误差为 1.61e-13。后者按谱带重用响应，重建 LC5.4 的 19 至 25 号节点。复算共享原响应、预处理和观测假设，独立的是对协方差的分解与似然计算。输出保存到脚本所在目录。计时、末位舍入及近重根截断处会随硬件与线性代数库变化。

## 如何读结果

- probes.json 使用 v191-step04-confirmation/probe-physical.npz 中四个中心的各一对观测。对每个固定观测用四个高斯协方差打分。反转第二天全部系数符号后比较参数对的对数似然差。另用 v191-step028-redo/physical.npz 复核 64 个原始模板对八条观测的归一化投影。只比较数值恒等式。
- rank_by_cut.csv 在一个锚点对两块分别做 Cholesky 白化。相关系数为白化交叉块的奇异值，丢弃第 r 个以后的典型相关对，精确高斯相对截断高斯的 KL 为 $-\tfrac12\sum_{j>r}\log(1-\rho_j^2)$。r_0.01 等是使该量不超过对应阈值的最小秩。separated 行省略分界处若干坐标后只考察两侧边缘关联，不代表条件独立，也不建议删掉中间频点。freq_other_cut 行用 left_dim/12 标识左侧频率数。
- full_pairs.csv 使用 p66-tdcii-lc54/known-answer.npz 归档的 64 条 G。在三个方向各取一对远点，共 192 个似然差。对照分日和分频两种单次二分，频率左 197、右 198，保留两天。dense 行是用新重建的稠密协方差复算归档绝对似然及其差值。full_abs_check 列是该方法不截断时的最大绝对对数似然误差。这里的 rank 与物理源数、模型方向容量无关。
- tree、fixed、hann 三套 nodes 与 pairs 表均使用六个远点加一个压力点，七个参数点两两配对，共 21×64 个相关比较。表中 iterations_completed 是已完成的内部节点数，max_rho 是单个参数点全部节点的最大奇异值，abs_logL_error 是单点绝对对数似然最大误差，pairs 表才是参数差值。未处理完整 26 点、独立 P、近邻导数或独立保留流。树中保留所有频率，叶块最多 32 个频点、实际 24 或 25 点。先白化子块，做兄弟块典型相关分解，保留主方向并用 $1\pm\rho$ 缩放正负组合，逐层累计半对数行列式。没有对非正定结果添加抖动。fixed 采用开发锚点每一日、每一实坐标的频率自协方差，供形状对照。hann 只用日窗频率行的 Gram。三套都包含坐标变换行列式。
- fft90.json 仅是 CPU 上固定合成平稳谱的一次矩阵向量乘法。三日 126 维微型算例与显式投影对照，90 天记录一次预热和五次测量。未计入源模板、真实频率依赖通道混合、不等臂、线性求解、行列式、学习修正或采样。
- comparison.png 两个面板的比较分母不同，横轴为每处分解允许保留的方向数。0.1 nat 虚线只对应一个数值指标。

所有选择均属看过历史开发结果后的探索。单点误差与 KL 小不能推出全域似然差合格。脚本广泛使用稠密矩阵和完整 SVD，不能作为生产速度或显存的依据。
