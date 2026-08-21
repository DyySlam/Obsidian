---
title: NumPy 数组与向量化
aliases:
  - 06-NumPy数组与向量化
tags:
  - ai课程/python
  - ai课程/numpy
  - ai课程/第3周
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# NumPy 数组与向量化

## 学习目标

- 理解标量、向量、矩阵和高维数组与 Shape 的关系。
- 掌握数组创建、属性、逐元素运算、矩阵乘法和聚合。
- 能使用 `reshape`、转置和增加/删除维度。
- 理解向量化为什么通常比 Python 循环更合适。
- 用 NumPy 完成线性模型的一次前向计算和损失计算。

前置：[[05-类对象与类型标注]]  
关联：[[AI-机器学习从0到1/02-机器学习数学/02-向量矩阵张量与范数|向量矩阵张量与范数]]、[[AI-机器学习从0到1/02-机器学习数学/03-矩阵乘法与线性变换|矩阵乘法与线性变换]]  
模块导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

## 1. 为什么学习 NumPy

机器学习的主要数据对象可以统一看成多维数值数组：

- 表格：`[样本, 特征]`
- 灰度图像：`[高度, 宽度]`
- 彩色图像批次：`[批次, 通道, 高度, 宽度]`
- 文本 Token：`[批次, 序列长度]`
- Transformer 隐藏状态：`[批次, 序列长度, 隐藏维度]`

NumPy 让我们围绕整个数组表达计算，而不是逐个元素编写 Python 循环。PyTorch Tensor 的大量接口和 Shape 规则与 NumPy 相似。

## 2. 从标量到高维数组

```python
import numpy as np

scalar = np.array(3.0)
vector = np.array([1.0, 2.0, 3.0])
matrix = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])
images = np.zeros((8, 3, 32, 32))

for name, array in [
    ("scalar", scalar),
    ("vector", vector),
    ("matrix", matrix),
    ("images", images),
]:
    print(name, array.shape, array.ndim, array.size)
```

| 对象 | Shape | `ndim` | `size` | 含义 |
|---|---|---:|---:|---|
| scalar | `()` | 0 | 1 | 标量 |
| vector | `(3,)` | 1 | 3 | 长度为 3 的向量 |
| matrix | `(2, 3)` | 2 | 6 | 2 行 3 列矩阵 |
| images | `(8, 3, 32, 32)` | 4 | 24576 | 8 张 RGB 图片 |

> [!important] `(3,)` 与 `(3, 1)` 不同
> `(3,)` 是一维向量；`(3,1)` 是二维列矩阵。二者在矩阵乘法和广播中行为不同，不要只看元素数量。

## 3. 创建数组

```python
zeros = np.zeros((2, 3))
ones = np.ones((2, 3))
full = np.full((2, 3), fill_value=7)
identity = np.eye(3)
sequence = np.arange(0, 10, 2)
points = np.linspace(0.0, 1.0, num=5)
```

核心结果：

```text
arange(0, 10, 2) → [0, 2, 4, 6, 8]
linspace(0, 1, 5) → [0.00, 0.25, 0.50, 0.75, 1.00]
```

- `arange` 更像 Python 的 `range`，按步长产生值。
- `linspace` 指定区间内一共要多少个等距点，适合画函数曲线。

## 4. `dtype` 与精度

```python
integers = np.array([1, 2, 3], dtype=np.int64)
floats = integers.astype(np.float32)

print(integers.dtype)  # int64
print(floats.dtype)    # float32
```

机器学习常见类型：

| dtype | 常见用途 |
|---|---|
| `float32` | 模型输入、权重和大多数训练计算 |
| `float64` | 高精度科学计算；NumPy 浮点默认常为它 |
| `float16` | 降低显存和提升特定硬件吞吐 |
| `int64` | 类别标签、索引、Token ID |
| `bool` | 掩码和条件筛选 |

类型影响精度、内存和可用操作。一个有一百万个元素的数组：

```text
float64：约 8 MB
float32：约 4 MB
float16：约 2 MB
```

这里只计算元素存储，不包含对象和运行时开销。

## 5. 逐元素运算

```python
x = np.array([1.0, 2.0, 3.0])
y = np.array([10.0, 20.0, 30.0])

print(x + y)   # [11. 22. 33.]
print(x - y)   # [ -9. -18. -27.]
print(x * y)   # [10. 40. 90.]
print(x / y)   # [0.1 0.1 0.1]
print(x ** 2)  # [1. 4. 9.]
```

`x * y` 是逐元素乘法，不是矩阵乘法。

常见逐元素函数：

```python
z = np.array([-1.0, 0.0, 1.0])

relu = np.maximum(z, 0.0)
sigmoid = 1.0 / (1.0 + np.exp(-z))

print(relu)
print(sigmoid)
```

Shape 在逐元素运算中通常保持不变：

```text
z [3] → ReLU → [3]
z [3] → Sigmoid → [3]
```

## 6. 向量化：用数组表达整体计算

目标：计算每个值的 $2x+1$。

Python 循环：

```python
values = [1.0, 2.0, 3.0]
outputs = []
for value in values:
    outputs.append(2 * value + 1)
```

NumPy 向量化：

```python
values = np.array([1.0, 2.0, 3.0])
outputs = 2 * values + 1
```

向量化的优势：

- 代码更接近数学表达。
- 底层循环由编译后的实现执行，通常更快。
- Shape 关系更明显。
- 更容易迁移到 PyTorch、GPU 和批处理思维。

> [!note]
> 向量化不等于“任何情况下都无脑创建巨大中间数组”。大型计算仍需关注内存、分块和数值稳定性。

## 7. 矩阵乘法

```python
x = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

w = np.array([
    [0.1, 0.2],
    [0.3, 0.4],
    [0.5, 0.6],
])

y = x @ w

print(y)
print(y.shape)  # (2, 2)
```

Shape 规则：

$$
[B,D_{in}] @ [D_{in},D_{out}] \rightarrow [B,D_{out}]
$$

本例：

$$
[2,3] @ [3,2] \rightarrow [2,2]
$$

手算第一个输出元素：

$$
y_{0,0}=1\times0.1+2\times0.3+3\times0.5=2.2
$$

完整输出：

```text
[[2.2, 2.8],
 [4.9, 6.4]]
```

`np.matmul(x, w)` 与这里的 `x @ w` 等价。不要和 `x * w` 混淆。

## 8. 聚合与 `axis`

```python
x = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

print(x.sum())        # 21.0，所有元素
print(x.sum(axis=0))  # [5. 7. 9.]，沿样本轴聚合
print(x.sum(axis=1))  # [ 6. 15.]，沿特征轴聚合
```

把 `x` 理解成 `[N, D] = [2, 3]`：

| 操作 | 被消去的轴 | 输出 Shape | 含义 |
|---|---:|---|---|
| `x.mean()` | 全部 | `()` | 所有值平均 |
| `x.mean(axis=0)` | 样本轴 N | `[D] = [3]` | 每个特征跨样本平均 |
| `x.mean(axis=1)` | 特征轴 D | `[N] = [2]` | 每个样本跨特征平均 |

保留聚合轴：

```python
feature_mean = x.mean(axis=0, keepdims=True)
print(feature_mean.shape)  # (1, 3)
```

`keepdims=True` 常用于后续广播，因为 `[1,3]` 比 `[3]` 更明确地表达“每个特征一个均值”。

## 9. 改变 Shape

### `reshape`

```python
x = np.arange(12)
matrix = x.reshape(3, 4)
batch = x.reshape(2, 2, 3)

print(matrix.shape)  # (3, 4)
print(batch.shape)   # (2, 2, 3)
```

改变 Shape 前后元素总数必须相等：

$$
12 = 3\times4 = 2\times2\times3
$$

自动推断一个维度：

```python
matrix = np.arange(24).reshape(2, -1, 4)
print(matrix.shape)  # (2, 3, 4)
```

### 展平

```python
image = np.zeros((3, 4, 4))
flat = image.reshape(-1)
print(flat.shape)  # (48,)
```

CNN 接全连接层时常将 `[B,C,H,W]` 展成 `[B,C×H×W]`，注意要保留 batch 维：

```python
images = np.zeros((8, 3, 4, 4))
flat = images.reshape(images.shape[0], -1)
print(flat.shape)  # (8, 48)
```

### 转置

```python
x = np.zeros((2, 3))
print(x.T.shape)  # (3, 2)
```

高维数组更适合明确给出轴顺序：

```python
images_nhwc = np.zeros((8, 32, 32, 3))
images_nchw = images_nhwc.transpose(0, 3, 1, 2)
print(images_nchw.shape)  # (8, 3, 32, 32)
```

轴变换：

```text
原轴 [N, H, W, C]
新轴 [0, 3, 1, 2]
结果 [N, C, H, W]
```

### 增加与删除长度为 1 的维度

```python
x = np.array([1.0, 2.0, 3.0])  # [3]
row = x[None, :]                 # [1, 3]
column = x[:, None]              # [3, 1]

print(row.shape, column.shape)
```

也可使用 `np.expand_dims`；删除长度为 1 的轴使用 `np.squeeze`，但应谨慎指定轴，避免意外删除 batch 维。

## 10. 拼接与堆叠

```python
a = np.array([[1, 2], [3, 4]])  # [2, 2]
b = np.array([[5, 6], [7, 8]])  # [2, 2]

rows = np.concatenate([a, b], axis=0)  # [4, 2]
columns = np.concatenate([a, b], axis=1)  # [2, 4]
new_axis = np.stack([a, b], axis=0)  # [2, 2, 2]
```

- `concatenate` 沿已有轴连接。
- `stack` 创建一个新轴。

例如把 32 张单图 `[3,224,224]` 堆成 batch：

```text
32 × [3,224,224] --stack axis=0→ [32,3,224,224]
```

## 11. 端到端例子：线性回归前向计算

对 4 个样本、2 个特征进行预测：

```python
import numpy as np

X = np.array([
    [1.0, 2.0],
    [2.0, 1.0],
    [3.0, 0.0],
    [0.0, 3.0],
], dtype=np.float32)

y_true = np.array([[5.0], [4.0], [3.0], [6.0]], dtype=np.float32)
w = np.array([[1.0], [2.0]], dtype=np.float32)
b = np.array([0.0], dtype=np.float32)

y_pred = X @ w + b
errors = y_pred - y_true
mse = np.mean(errors ** 2)

print("X:", X.shape)
print("w:", w.shape)
print("b:", b.shape)
print("y_pred:", y_pred.shape)
print("errors:", errors.shape)
print("mse:", mse.shape, float(mse))
```

Shape 全流程：

```text
X                    [4, 2]
w                    [2, 1]
X @ w                [4, 1]
b                    [1]，广播到 [4, 1]
y_pred               [4, 1]
y_true               [4, 1]
errors               [4, 1]
errors ** 2          [4, 1]
mean                 []，标量
```

这个例子只完成前向传播和损失计算。参数如何根据损失更新，将在 [[AI-机器学习从0到1/03-经典机器学习/03-线性回归|线性回归]] 和 [[AI-机器学习从0到1/04-深度学习基础/04-反向传播逐梯度手算|反向传播逐梯度手算]] 中展开。

## 12. View、Copy 与原地修改

某些 NumPy 操作返回共享底层数据的视图：

```python
x = np.array([1, 2, 3, 4])
view = x[1:3]
view[0] = 99

print(x)  # [1, 99, 3, 4]
```

需要独立数据时显式复制：

```python
copy = x[1:3].copy()
```

是否共享内存会影响预处理数据和调试结果。不要假设“赋给新变量”就一定复制了数组。

## 13. 常见错误

> [!bug] 把 `*` 当矩阵乘法
> `*` 是逐元素乘，`@` 是矩阵乘。两者即使都能运行，语义也可能完全不同。

> [!bug] 丢失 batch 维
> `images.reshape(-1)` 会把整个 batch 也展平。通常应使用 `images.reshape(images.shape[0], -1)`。

> [!bug] `axis` 选反
> 对 `[N,D]` 求特征均值应使用 `axis=0`，因为要跨样本聚合并保留 D。

> [!bug] 整数数组承载浮点结果
> 创建训练数据时显式使用合适的浮点 dtype。

> [!bug] 视图被意外修改
> 切片可能共享内存；需要隔离时调用 `.copy()`。

## 14. 练习

### 练习 1：Shape 追踪

```python
x = np.zeros((10, 3, 8, 8))
y = x.reshape(10, -1)
z = y @ np.zeros((192, 5))
```

写出 `y`、`z` 的 Shape。

> [!question]- 答案
> 每个样本有 $3\times8\times8=192$ 个值，所以 `y` 为 `[10,192]`，`z` 为 `[10,5]`。

### 练习 2：标准化预备

对 `[N,D]` 数组分别计算每个特征的均值和标准差，要求结果保留为 `[1,D]`。

> [!question]- 参考答案
> ```python
> mean = x.mean(axis=0, keepdims=True)
> std = x.std(axis=0, keepdims=True)
> ```

### 练习 3：参数量

输入 `[32,100]` 经过权重 `[100,20]` 和偏置 `[20]`，输出 Shape 与参数量分别是多少？

> [!question]- 答案
> 输出 `[32,20]`；参数量 $100\times20+20=2020$。

## 15. 完成检查

- [ ] 能解释 `shape`、`ndim`、`size` 和 `dtype`。
- [ ] 能区分逐元素乘法与矩阵乘法。
- [ ] 能根据 `axis` 判断聚合后的 Shape。
- [ ] 能正确展平 batch 中的每个样本。
- [ ] 能追踪线性回归前向与 MSE 的 Shape。
- [ ] 已完成三个练习。

## 下一课

[[07-NumPy广播索引与随机数]]
