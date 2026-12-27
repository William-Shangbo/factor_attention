# QRT 十因子基准模型 V1

对应 2026 年 4 月报告《Prior-Informed Factor Learning on the Stiefel Manifold》。复现所得参数与原始 `submission.csv` 一致。

## 复现

本次使用 Python 3.11.11、NumPy 2.4.3、pandas 3.0.1 和 macOS Accelerate。按照[仓库说明](../README.md)放置两份原始 CSV。在仓库根目录执行以下命令，安装路径指向本地的 `data_preprocessor` 仓库。

```bash
python -m pip install ../../data_preprocessor -r benchmark/requirements.txt
python -m benchmark.benchmark
python -m benchmark.verify
```

`benchmark.py` 只读取 `data/` 中原始的 X 和 Y，重建 `results/training.csv` 与 `results/submission.csv`。`verify.py` 独立构造滑动窗口并复算得分，核对 Cayley 更新公式、正交性和 `reference/submission.csv` 中的全部参数。输入数据和参考参数均有 SHA-256 校验。

## 数据处理

50 只股票各有 754 天的收益率。预测第 t 日时，依次取第 t−1 至 t−250 日的收益率。按日期、股票排列后，X 的形状为 25,200 × 250。Y 取第 250 至 753 日的真实收益率，逐项核对日期和股票编号。每个预测日计算 50 只股票的预测向量与实际向量的余弦相似度，最后对 504 天取平均。

## Stiefel 流形与 Cayley retraction

报告第 6 页的约束是 A ∈ St(250, 10)，即 AᵀA = I₁₀。先用 Gram–Schmidt 正交化金融先验，随机起点用 QR 分解生成。每轮固定 A，用最小二乘法拟合 β。按下式更新 A，再重新拟合 β。

$$
r=XA\beta-y,\quad H=X^\top r\beta^\top,\quad D=H/\|H\|_F,\quad G=DA^\top-AD^\top.
$$

$$
\left(I+\frac{\tau}{2}G\right)A_{k+1}
=\left(I-\frac{\tau}{2}G\right)A_k,\qquad \tau=0.3.
$$

G 是反对称矩阵，所以 Cayley 变换是正交矩阵。左乘这个变换保持 A 的列内积。代码通过求解线性方程实现更新，逐次检查 AᵀA 与单位矩阵的最大元素差。超过 10⁻⁶ 时立即终止。

## 训练记录

金融先验迭代 1,000 次。Notebook 中第 5 号因子使用 5 天，与第 0 号共线。原先验补充方向的种子未记录，本次固定为 42，因此该起点单独得到 0.1330058598。PDF 第 4 页列出的第 5 号因子为 10 天。随机搜索采用 Notebook 记录的 12 个起点，种子 2000 至 2011，各训练 300 次。

最优结果来自种子 2010 的第 159 次更新。训练平均余弦相似度为 **0.133349652400**，全部 4,600 次更新的最大正交误差为 7.18 × 10⁻¹⁴。导出时逐行展开 A，再追加 β 的 10 个系数。2,510 个参数与原文件的最大绝对差约为 7.0 × 10⁻¹⁵。
