# D3 准入材料预检

沿用第七轮总协议和 [D3 子协议](../../../../../configs/research/route-b/v1961-d2-round7/d3/protocol.json)。本轮核验已开放的开发 A 档案与四个控制中心的逐轴证书。开发 B、确认 A/B 继续封存。原 LC5.9 正式采样和 P6.6.6 长链继续暂停。

## 逐轴收据

对 a-010、a-012、a-013、a-040 各读 720 个重建源库系数批次，共 218,547 个源。复算固定白化下的相位平方和与独立四射线求和。两条路径的全部标签、两类半径、Gram 与迹收据均与原档案逐位相符。每中心还核验 4,096 项独立投影，并对照两个模型的全张量收缩见证。

|证据|实测|
|---|---:|
|控制中心|4|
|原图内每中心通过轴数|256|
|相位公式区间全部相交|1,024|
|两条路径逐轴检查的总误差预算|2,048|
|最大相对算术误差上界|约 1.105×10⁻¹²|
|最大相对白化误差上界|约 7.121×10⁻¹³|
|最大相对合计误差上界|约 1.700×10⁻¹²|

审计器以精确二进制有理数计算标签半径和下端点，沿用 4×10⁻¹¹ 算术、2×10⁻¹¹ 白化与 10⁻¹⁰ 总门槛。[重放记录](coefficient-replay.json) · [逐中心收据](axis-receipts.json) · [逐轴误差上界](axis-bounds.csv)

标签以冻结重建库二进制系数为输入定义，保留历史源库指纹失败与历史逐源误差上界未认证的记录。四图收据只覆盖上述同一白化及轴顺序。52 个中心的原 .3/.4 数值交接有效，其中其余 48 个中心目前缺少本项同基 256 轴收据。后续须以实际登记的 D3 集合确定逐轴证书分母。

## 隔离清单

核验了开发 A 的 52 个参数中心、13 层、104 个 8 对观测块和 832 对 G/P。脚本重算每个参数点、每个 G、P 实现、每对及每个观测块的指纹，核验源相位、仪器平稳创新和匹配高斯系数的块指纹与签名存档，并展开 2,496 个原始随机键。上述材料内部均未发现重复。相位、创新和匹配高斯系数指纹来自原密封收据，此处未生成新的物理实现。

[角色清单草案](role-inventory.json) 以整个中心为分配单位，所有角色待签。清单允许登记固定源目录及响应、窗口和模型坐标的共享，跨角色的随机实现必须独立。已开放开发 A 的档案可以用于授权的开发任务，不能进入独立物理复验。清单内的 14 个合成负向案例均拒绝，涵盖随机键、参数、源相位、仪器创新、匹配 G、观测指纹、缺字段、重叠块、缺角色和已开放数据冒充独立等。

四项 D3 原准入条件中，.3/.4 数值交接已签。独立合成候选、拟用集合完整的逐轴证书，以及拟合、选型、独立复验的正式隔离清单仍缺。本轮 [判定收据](decision.json) 不签发物理拟合或角色划分。

## 复核

在仓库根目录执行。独立审计只读取已归档输入。全系数重放另需本地已开启的开发 A 重建源库，计时随机器改变。

~~~sh
export PYTHONPATH="$PWD/src:$PWD/scripts/research/route-b:$PYTHONPATH"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
s=scripts/research/route-b
c=configs/research/route-b/v1961-d2-round7
r=results/research/route-b/v1961-d2-round7/d3
o=$(mktemp -d)
python3 -B "$s/audit-tdcii-v1961-d2-round7-d3.py" \
  --protocol "$c/d3/protocol.json" --parent "$c/protocol.json" \
  --coefficient-replay "$r/coefficient-replay.json" --out "$o"
for f in axis-bounds.csv axis-receipts.json decision.json isolation-audit.json role-inventory.json; do
  cmp "$r/$f" "$o/$f"
done

# BANK_ROOT 指向已有的开发 A 重建源库
python3 -B "$s/replay-tdcii-v1961-moments-labels.py" > "$o/new-coefficient-replay.json"
~~~
