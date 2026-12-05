# 混合层流控制垂尾转捩位置建模

本仓库的 Python 脚本用于预测混合层流控制（HLFC）垂尾的边界层转捩位置。分区深度神经网络（PDNN）先用随机森林识别转捩所属的分区，再用对应的深度神经网络进行回归，以处理转捩位置的突变。仓库同时提供 SVM、RBF 和 DNN 对比模型。[论文 DOI](https://doi.org/10.1051/jnwpu/20264440643)

## 仓库结构

| 目录 | 建模构型 | 脚本 |
| --- | --- | --- |
| [`Infinite_Span/`](Infinite_Span/) | 无限展长 | `SVM.py`、`RBF.py`、`DNN.py`、`PDNN.py` |
| [`Finite_Span/`](Finite_Span/) | 有限展长 | `SVM.py`、`RBF.py`、`DNN.py`、`PDNN.py` |

`SVM.py` 使用支持向量回归（SVR），`RBF.py` 使用径向基函数插值，`DNN.py` 使用深度神经网络回归，`PDNN.py` 使用随机森林分类与分区神经网络回归。

## 安装依赖

建议使用 Python 3.11 和独立的 Python 环境。有限展长的神经网络脚本使用 `root_mean_squared_error`，需要 scikit-learn 1.4 或以上版本。[scikit-learn 文档](https://scikit-learn.org/1.4/modules/generated/sklearn.metrics.root_mean_squared_error.html)

```bash
python -m pip install numpy "pandas<3" scipy "scikit-learn>=1.4" torch
```

## 准备数据

仓库未附带 `dataset.csv`。运行前需准备带表头的原始数值数据，并保留列顺序。脚本按位置读取原表第 1–3 列和第 5–10 列，其中第 1 列为构型编号，第 2–3 列为马赫数和飞行高度，第 5–6 列为吸气系数和侧滑角，第 9–10 列为背风面和迎风面的转捩位置。

以下路径以脚本所在目录为当前工作目录。

| 脚本 | 默认读取路径 | 数据文件位置 | 编码 |
| --- | --- | --- | --- |
| `Infinite_Span/` 下的全部脚本 | `../dataset.csv` | 仓库根目录 | GBK |
| `Finite_Span/` 下的 `SVM.py`、`RBF.py`、`DNN.py` | `../dataset.csv` | 仓库根目录 | UTF-8 |
| `Finite_Span/PDNN.py` | `../../dataset.csv` | 仓库的上一级目录 | UTF-8 |

如果希望有限展长的 PDNN 与其他有限展长脚本共用仓库根目录中的数据文件，可将 `Finite_Span/PDNN.py` 的读取路径改为 `../dataset.csv`。

## 运行实验

从仓库根目录进入对应子目录，再执行脚本。例如，运行无限展长 PDNN：

```bash
cd Infinite_Span
python PDNN.py
```

运行有限展长 PDNN 时，同样从仓库根目录开始：

```bash
cd Finite_Span
python PDNN.py
```

可将 `PDNN.py` 替换为同目录下的其他模型脚本。各脚本使用 10 个随机种子重复划分数据，每次将 90% 的样本用于训练、10% 用于测试。评估结果以 `.dat` 文件写入当前工作目录，无限展长脚本记录决定系数（R²），有限展长脚本还记录均方根误差（RMSE）。神经网络训练脚本也可在当前目录保存 `.pth` 权重。

两个 `PDNN.py` 均单独报告随机森林的分类准确率，并依据测试样本的真实分区标签计算回归指标。

## 论文引用

如果在研究中使用本仓库的代码或方法，请引用以下论文。

> 刘程鹏, 但炬良, 李帝辰, 等. 基于分区神经网络的混合层流控制垂尾转捩位置建模方法[J]. 西北工业大学学报, 2026, 44(4): 643–654. [DOI 10.1051/jnwpu/20264440643](https://doi.org/10.1051/jnwpu/20264440643)

```bibtex
@article{Liu2026PDNN,
  author  = {刘程鹏 and 但炬良 and 李帝辰 and 张铁军 and 许晨舟 and 宋文萍},
  title   = {基于分区神经网络的混合层流控制垂尾转捩位置建模方法},
  journal = {西北工业大学学报},
  year    = {2026},
  volume  = {44},
  number  = {4},
  pages   = {643--654},
  doi     = {10.1051/jnwpu/20264440643},
  url     = {https://doi.org/10.1051/jnwpu/20264440643}
}
```
