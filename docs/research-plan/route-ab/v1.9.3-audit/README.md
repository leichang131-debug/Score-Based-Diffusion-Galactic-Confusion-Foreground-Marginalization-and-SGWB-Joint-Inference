# v1.9.3 · 90 天计算方案的开发复算

[技术执行方案](../route-ab-implementation-plan-v1.9.3.pdf) · [上轮研究备忘](CW90-plan.md) · [数值核对](verification.json) · [独立目录重放](replay.json) · [SHA-256 清单](SHA256SUMS)

本目录用于筛选求解器。复用历史 G/P 和合成平稳谱，未启动训练或长链，未接触未见确认流。**没有签发第 06 项或 90 天生产许可。** 上轮原稿的相对路径按解压目录编写。在仓库内请按本文的临时目录步骤执行，避免改写归档。

![两天等臂的单切分与递归分频对照](comparison.png)

## 看图与判断

| 计算 | 数据和分母 | 可核对的结果 |
|---|---|---|
| [60 维切片](probes.json) | 已公开 4 个中心各一对 G/P，第二日反号 | 一个银河参数对改变 0.739848 nat。每日功率相同，跨日相位仍可改变似然差。 |
| [分块秩](rank_by_cut.csv) | 一个 4,740 维物理锚点，双方边缘分别白化 | 以尾部 KL ≤ 0.01 nat 为诊断尺度，按天需 1,179 个方向，按频率需 24 个。该尺度不保证似然差。 |
| [图 A](full_pairs.csv) | 64 条公开 G，3 对远点，每种设置 192 个差值 | 保留 24 个方向，按天与按频率的最大误差分别约 4.846 和 0.0319 nat。 |
| [图 B 普通树](tree_pairs.csv) · [固定锚点](fixed_pairs.csv) · [仅用窗](hann_pairs.csv) | 同一批 G，6 个远点及压力点两两配对，每种设置 21 × 64 个差值 | 秩 48 时最大误差依次约 2.346、0.0166、0.0281 nat。1,344 个差值共享观测和参数点。 |
| [FFT 原型](fft90.json) | 126 维显式投影与 90 天 CPU 合成算子 | 原单次宽带乘法中位数约 0.142 秒。无物理银河、完整分解、求解、行列式、训练和采样。 |

**局限**　最大误差小只支持继续开发。没有完成全部 26 点的 325 组参数对、独立物理 P、近邻得分和曲率、长窗秩增长或 GPU 耗时验收。图 B 保留全部 395 个频点，最大叶宽 32，实际叶宽 24 或 25。叶间校正共 15 次。分块保留秩与非高斯模型方向容量无关，详见 [原始字段说明](README.original.md)。

## 只读核对

在仓库根目录用 Python 3.11 和 NumPy 执行。原始目录的 22 个文件均保留，旧说明文件改名为 README.original.md，原清单保留为 SHA256SUMS.original。核验脚本保留这两个文件的对应关系。CSV 保留原始 CRLF 字节。

```bash
A=docs/research-plan/route-ab/v1.9.3-audit
(cd "$A" && shasum -a 256 -c SHA256SUMS)
python3 -B "$A/verify.py"
```

[verify.py](verify.py) 校验原归档和已记录的输入摘要，直接从精度矩阵的跨日子块计算反号效应，按三角解与精度矩阵复核 512 个模板投影。原始 G 参考用于核对 64 条唯一观测、面板分母以及三个高斯近似的差值极差和均方根。脚本还核对归档 FFT 的维度、正定性检查及五次计时中位数。轻量核对不重建 4,740 维稠密矩阵。

## 全量开发重放

使用 [e7c9a19f55](https://github.com/leichang131-debug/Score-Based-Diffusion-Galactic-Confusion-Foreground-Marginalization-and-SGWB-Joint-Inference/tree/e7c9a19f55fbc3fc6875ea7fabb1d9fe54f1461e) 的仓库物理代码、本项目的 Triangle、PyCBC、NumPy、SciPy 和 Matplotlib 环境，以及已有 TDC II 源表和轨道。预留 2 GB 以上临时盘和数 GB 内存。build_cov.py 及 build_far.py 会执行 [v1.9.2 的物理构造段](../v1.9.2-audit/spectral_information.py)，须使用对应可信源码。运行期间保留所有远点矩阵供不同方法共同读取。

```bash
set -e
A=docs/research-plan/route-ab/v1.9.3-audit
R="$(mktemp -d)"
cp "$A"/*.py "$R"/
export PYTHONPATH="src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python3 -B "$R/fft90.py"
python3 -B "$R/build_cov.py" "$R/anchor.npy"
python3 -B "$R/ranks.py" "$R/anchor.npy"
python3 -B "$R/build_far.py" "$R/cov" 25 19 20 21 22 23 24
python3 -B "$R/likelihood_cuts.py" "$R/cov"
python3 -B "$R/tree.py" "$R/cov"
python3 -B "$R/whitened_tree.py" "$R/anchor.npy" "$R/cov"
python3 -B "$R/hann_tree.py" "$R/cov"
python3 -B "$R/plot.py"
python3 -B "$A/verify.py" --replay "$R"
```

重放与原复算共用模拟器和公开观测。重放报告逐表汇总绝对差，实测时间单列。记录级核对容差为 60 维探针 1e-10，8 张 CSV 非计时数值的绝对差小于 1e-5。它们只判断数值复现，不替代技术执行方案中的物理及采样门槛。脚本保留完整 SVD 和稠密矩阵以测误差，无法用其时间估算生产工期。

### 本次重放记录

[重放原始表和两份 JSON](replay/) 保留独立运行输出。锚点投影相对 Frobenius 误差为 1.51e-13。八表共 138 行，排除时间列后，与旧表的最大绝对差为 1.89e-8 以下。秩 48 的窗预白化树在 1,344 个比较中的最大误差复算为 0.0280817320 nat。90 天 946 点合成乘法新中位数为 0.13937 秒。不同脚本在本次重放中并发运行，计时仅供复核记录。建议复现时按上面的串行顺序执行。
