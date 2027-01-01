# v1.9.6.1 复算与发布检查

[PDF](../route-ab-implementation-plan-v1.9.6.1.pdf) · [源文件](../route-ab-implementation-plan-v1.9.6.1.tex) · [六项证据](../v1.9.6.1-evidence.md) · [复算明细](reanalysis/README.md) · [校验结果](../v1.9.6.1-verification.json) · [文件指纹](SHA256SUMS)

## 核验随版结果

在本次提交的仓库根目录使用 Python 3.11 或更高版本，安装 NumPy、pypdf、pypdfium2 与 Pillow。保留基准提交 407a54d 的 Git 历史。以下命令默认只读。最后一条也会执行前两条。

~~~sh
a=docs/research-plan/route-ab/v1.9.6.1-audit
python3 -B "$a/icc_report.py"
python3 -B "$a/budget.py" --check
python3 -B "$a/verify.py"
~~~

- [icc_report.py](icc_report.py)按中心数、重复数及 ICC 值匹配原始 JSON。检查 20 格、两个报告指纹、行顺序不敏感和五项拒绝。仅当需要重建勘误段落时显式给出 --write。该操作不改动原成本数据。
- [budget.py](budget.py)校验缓存原始节点和冻结输入，复算点对、曲率、内存与窗口。输出见 [budget.json](budget.json)。工期使用假定吞吐率。实测九十天吞吐、物理样本量、正式日期保留空值。
- [verify.py](verify.py)检查出版物、页面导航、脚本与收据，逐一核对方向和模型分母、极小概率的十进制对数、样本数临界点和不放行状态。可另在仓库根目录运行 shasum -a 256 -c "$a/SHA256SUMS"。本版本清单包含三处索引和两份勘误报告，后续版本修改入口时请在本版提交上复核。
- [原始复算步骤](reanalysis/README.md)说明如何在临时目录用六个脚本重新生成结果，含四个原检查器的独立重放。仅从头计算逐源四、六阶投影需要本地已开放重建源库。已归档逐项投影可用于其余复算。全部旧收据仍按原提交解释，未重开任何保留流。

## 重建补充册

使用含 ctex、TikZ、Fandol 的 TeX Live 与 XeLaTeX。原版使用宋体和黑体，缺少系统字体时使用 Fandol。字体和编译器版本可能影响分页。单独编译本册，无须重建主册。

~~~sh
set -e
build=$(mktemp -d)
a=docs/research-plan/route-ab/v1.9.6.1-audit
name=route-ab-implementation-plan-v1.9.6.1
for pass in 1 2 3
do
  xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
    -output-directory="$build" "$a/../$name.tex" > "$build/pass$pass.txt"
done
python3 -B "$a/verify.py" --build-dir "$build"
pdftoppm -scale-to 1000 -png "$build/$name.pdf" "$build/page"
~~~

附加的构建检查核对源码摘要、编译日志、文字、导航和页数，不要求 PDF 内嵌时间戳相同。渲染后逐页查看表格、公式、中文和页码。发布时在校验过的目录中用 --build-dir 和 --emit-dir 指定临时目录生成两份清单。默认检查不会改写仓库。
