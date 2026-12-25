# TDC II 两天等臂审核复算
固定仓库提交 06c49ec477fc3df16a3c7689e13d7ab5a2691b51。本地探索性诊断，未启动正式 06、模型训练或 MCMC。没有改动已登记的验收标准。独立观测计数不能由链状态数或不同采样流替代。

## 阅读顺序
1. overview.png 和 bands.csv 汇总一个注入中心的解析诊断。五散点单独取完整带零基位置 0、1、197、198、394。16、32、64、128 点分别取历史低、中、高连续子带。395 为原两天等臂全带。H_P 是白化总协方差下逐源随机相位的四阶累积量负双迹。lower_bound_active 用在该子带参与计算的源行数作分母，全部 218547 行作分母的更保守下界在日志的独立三角解中。rho 是白化前景功率占比。no_SW 和 shift 分别比较移除声波和把峰频改为 20.732 mHz。KL 与单次 SD 单位都是 nat，其余参数固定。后一个峰频按已观察后验选择，只能用于诊断。KL 不是贝叶斯因子或十维参数恢复率。
2. taiji_capacity_replay.py 和同名 txt 重建响应、核对原五点协方差、交叉求解。归一后两侧三角解的独立迹与 H_chol、LU 两种逐源结果分列。Q 行为未缩放坐标下的绝对逆乘积残差，全带病态，引用 H 只保留约 66.21。两种数值求解共用响应和物理约定。完整复算需要约 2 GiB 临时磁盘。
3. spectral_information.py 和 signal.txt 重建有限窗高斯协方差并用白化对数行列式和直接形式相互校对。每行依次为过程秒数、标签、对照、每日点数、起始位置、KL、单次 SD、第二算法 KL。脚本已将原运行时读取的共同函数内联。
4. tdc_post05_reweight.py 和 posterior.txt 按同一观测把 B 重加权到 D，先从含 logit 雅可比的存档目标还原似然。协方差的 AST、声波频谱使用 Chebyshev 插值，并抽查直接端点。TV 按归一化权重的平均绝对偏差的一半估计。权重有效比例不等于链 ESS，无法排除两种方法未共同探索的模式。第 6 至 9 号为四个 SGWB 坐标，宽度分母为先验等尾 95% 区间。局域导数投影未施加先验限制。
5. tdc_dsm05.py 和同名 txt 对每条链从保留段起点每 94 步取一行。B-N 为相同训练种子的 B 减无 DSM，同一中心每组每批 512 个状态。1 和 3 对应首、次训练种子。B1-B2 为跨训练种子差，两次打印同一值。全部是自然对数单位。权重来自已归档的同预算消融，未进行新训练。
6. local_metrics.py 和同名 txt 重算交叉压力层、六阶、相对真值的网格变化、低 AST 区域及声波在注入峰频处的谱幅度。共同恶化中心的最优缩放只用作事后归因。
## 复算方法
在绑定上述提交的研究仓库根目录，使用既有 Python 3.11、NumPy、SciPy、Matplotlib、Triangle、PyCBC 和原 TDC II 本机数据。附件不含原始目录或完整采样链。把下方 AUDIT 指向解压位置。各脚本向标准输出打印结果，重绘时 overview.py 读取同目录中的 taiji_capacity_replay.txt 和 signal.txt。中文图使用 macOS Heiti SC 字体。可按本地环境修改 Python 与字体路径。

```bash
export AUDIT=/absolute/path/to/audit
export PYTHONPATH=src:scripts/research/route-b:scripts/research/route-a:external/triangle-simulator:environments/triangle-gb/.venv/lib/python3.11/site-packages:runs/research/route-b/p6-tdcii/p6.5/diagnostics-site
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3.11 -B "$AUDIT/taiji_capacity_replay.py" > "$AUDIT/taiji_capacity_replay.txt"
python3.11 -B "$AUDIT/spectral_information.py" > "$AUDIT/signal.txt"
python3.11 -B "$AUDIT/tdc_post05_reweight.py"
python3.11 -B "$AUDIT/tdc_dsm05.py"
python3.11 -B "$AUDIT/local_metrics.py"
python3.11 -B "$AUDIT/overview.py"
```
