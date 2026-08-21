---
title: Python 与机器学习环境
aliases:
  - 第一课
tags:
  - ai课程/python
  - ai课程/第1周
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# Python 与机器学习环境

## 学习目标

完成本课后，你应该能够：

- 解释 Python、包、虚拟环境和 Jupyter 分别是什么。
- 在终端确认 Python 和包管理工具是否可用。
- 创建隔离的虚拟环境。
- 运行第一个 NumPy 和 PyTorch Tensor 示例。
- 初步理解 Shape、dtype 和 device 三个贯穿全课程的属性。

前置：无。  
课程导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

## 1. 先建立一张地图

```mermaid
flowchart LR
    CODE["Python 代码"] --> ENV["虚拟环境"]
    PKG["NumPy、Pandas、PyTorch"] --> ENV
    ENV --> CPU["CPU 运行"]
    ENV --> GPU["GPU 加速（可选）"]
    NOTE["Jupyter Notebook"] --> CODE
    PY[".py 文件"] --> CODE
```

- **Python**：执行程序的语言和解释器。
- **包**：别人写好、可以复用的代码，例如 NumPy 和 PyTorch。
- **虚拟环境**：为一个项目隔离 Python 包，避免不同项目的版本互相冲突。
- **Jupyter**：把代码、输出、公式和文字放在同一份交互式文档中。
- **终端**：输入命令、运行脚本和管理环境的工具。

> [!warning] 常见误区
> Jupyter、VS Code 或 PyCharm 是工作界面，不是 Python 本身；安装了编辑器不一定意味着解释器和项目依赖已经正确配置。

## 2. 为什么需要虚拟环境

假设项目 A 依赖某个包的 1.x 版本，项目 B 依赖它的 2.x 版本。如果全部安装到同一个全局 Python，升级 B 可能破坏 A。虚拟环境相当于每个项目拥有独立的工具箱。

本课程可选择以下任一方案：

- Python 内置 `venv`：概念简单，适合入门。
- Conda：除 Python 包外还能管理更多二进制依赖。
- uv：安装和解析依赖速度快。

初学阶段不需要同时使用三套工具。本课程示例默认使用 `venv`，以后需要 GPU 或复杂科学计算环境时再介绍其他方案。

## 3. 环境检查

在终端依次运行：

```bash
python3 --version
python3 -m pip --version
git --version
```

你需要关注的是命令能否执行，而不是强求输出与示例一字不差。

## 4. 创建课程虚拟环境

在将来存放练习代码的项目目录中运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

激活后，终端提示符通常会出现 `(.venv)`。检查当前解释器：

```bash
python -c "import sys; print(sys.executable)"
```

其路径应指向当前项目的 `.venv`。

> [!note] Windows 差异
> Windows PowerShell 的激活命令通常是 `.venv\Scripts\Activate.ps1`。本课程当前环境是 macOS，因此正文命令优先使用 macOS/Linux 写法。

## 5. 安装第一批包

```bash
python -m pip install numpy pandas matplotlib scikit-learn jupyterlab torch
```

第一阶段各包的作用：

| 包 | 用途 |
|---|---|
| NumPy | 数组、向量、矩阵和数值计算 |
| Pandas | 表格数据读取、清洗和分析 |
| Matplotlib | 绘图 |
| scikit-learn | 经典机器学习算法和评估工具 |
| JupyterLab | 交互式实验环境 |
| PyTorch | 深度学习与自动微分 |

## 6. 第一个 Tensor Shape 示例

### NumPy

```python
import numpy as np

x = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

print(x)
print("shape:", x.shape)
print("dtype:", x.dtype)
```

预期的核心信息：

```text
shape: (2, 3)
```

这表示 `x` 有 2 行、3 列。以后会写成：

$$
x \in \mathbb{R}^{2 \times 3}
$$

### PyTorch

```python
import torch

x = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

w = torch.tensor([
    [0.1],
    [0.2],
    [0.3],
])

y = x @ w

print("x:", x.shape, x.dtype, x.device)
print("w:", w.shape, w.dtype, w.device)
print("y:", y.shape, y.dtype, y.device)
print(y)
```

Shape 变化：

| 变量 | 含义 | Shape |
|---|---|---|
| `x` | 2 个样本，每个样本 3 个特征 | `[2, 3]` |
| `w` | 3 个输入特征到 1 个输出的权重 | `[3, 1]` |
| `y = x @ w` | 每个样本得到 1 个输出 | `[2, 1]` |

矩阵乘法遵循：

$$
[2,3] @ [3,1] \rightarrow [2,1]
$$

中间的两个 `3` 必须相等，输出保留外侧的 `2` 和 `1`。这条规则以后会直接用于全连接层、Attention 和各种投影层。

## 7. Shape、dtype 和 device

### Shape

Tensor 每个轴的长度。例如图像批次常写成 `[B, C, H, W]`：

- `B`：batch size，一批有多少张图。
- `C`：channel，通道数。
- `H`：height，高度。
- `W`：width，宽度。

### dtype

元素的数据类型，例如：

- `float32`：常见训练浮点类型。
- `float16`、`bfloat16`：常用于混合精度训练。
- `int64`：PyTorch 中 Token ID、类别标签的常见类型。

### device

Tensor 所在的计算设备，例如 CPU、CUDA GPU 或 Apple Silicon 的 MPS。模型参数和输入 Tensor 通常必须位于同一设备。

## 8. 最小自检脚本

```python
import sys
import numpy as np
import torch

print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
```

没有 CUDA 并不妨碍前半程学习。小规模模型可以在 CPU 上运行，Apple Silicon 设备还可能使用 MPS。

## 9. 常见错误

> [!bug] `command not found: python`
> macOS 上通常使用 `python3`。激活虚拟环境后再使用 `python`。

> [!bug] `ModuleNotFoundError`
> 常见原因是包安装到了另一个 Python。使用 `python -m pip install 包名`，确保安装器属于当前解释器。

> [!bug] Notebook 使用了错误环境
> Jupyter 的 Kernel 可能不是终端中激活的环境。以后会专门配置并检查 Kernel 路径。

> [!bug] Tensor 设备不一致
> 输入在 CPU、模型在 GPU 时会报错。检查每个 Tensor 的 `.device`。

## 10. 本课练习

### 练习 1：环境说明

记录以下命令的实际输出：

```bash
python3 --version
python3 -m pip --version
git --version
```

### 练习 2：Shape 预测

不要运行代码，先写出 `c.shape`：

```python
import torch

a = torch.randn(4, 5)
b = torch.randn(5, 2)
c = a @ b
```

> [!question]- 查看答案
> `c.shape == torch.Size([4, 2])`，因为 `[4, 5] @ [5, 2] → [4, 2]`。

### 练习 3：改变批次大小

把上例中 `a` 的 Shape 改为 `[10, 5]`：

- `b` 是否需要修改？
- 输出 Shape 是什么？
- 哪个维度代表样本数量？

> [!question]- 查看答案
> `b` 不需要修改；输出为 `[10, 2]`；第一个维度 `10` 是样本数量。

## 11. 完成检查

- [ ] 能解释虚拟环境解决什么问题。
- [ ] 能找到当前 Python 解释器路径。
- [ ] 能成功导入 NumPy 和 PyTorch。
- [ ] 能解释 `[2, 3] @ [3, 1] → [2, 1]`。
- [ ] 能说出 Shape、dtype 和 device 的区别。
- [ ] 已完成三个练习。

## 下一课

[[02-变量类型条件和循环]]
