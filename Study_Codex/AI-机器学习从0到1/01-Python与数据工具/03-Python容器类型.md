---
title: Python 容器类型
aliases:
  - 03-Python容器类型
tags:
  - ai课程/python
  - ai课程/第1周
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# Python 容器类型

## 学习目标

- 掌握列表、元组、字典和集合的核心操作。
- 理解可变对象与不可变对象的基本区别。
- 使用索引、切片和推导式处理小规模数据。
- 能看懂训练配置、样本记录和模型输出中的嵌套容器。

前置：[[02-变量类型条件和循环]]  
模块导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

## 1. 四种常用容器

| 类型 | 写法 | 有序 | 可修改 | 重复元素 | 常见用途 |
|---|---|---:|---:|---:|---|
| 列表 `list` | `[1, 2]` | 是 | 是 | 允许 | 样本、损失历史 |
| 元组 `tuple` | `(1, 2)` | 是 | 否 | 允许 | Shape、固定配置 |
| 字典 `dict` | `{"lr": 0.1}` | 按插入顺序 | 是 | 键唯一 | 配置、结构化样本 |
| 集合 `set` | `{1, 2}` | 否 | 是 | 不允许 | 去重、成员判断 |

## 2. 列表：有顺序的可变序列

```python
losses = [0.92, 0.67, 0.51]

print(losses[0])   # 0.92，第一个元素
print(losses[-1])  # 0.51，最后一个元素
print(len(losses)) # 3
```

### 索引与切片

```python
values = [10, 20, 30, 40, 50]

print(values[1:4])  # [20, 30, 40]
print(values[:3])   # [10, 20, 30]
print(values[::2])  # [10, 30, 50]
print(values[::-1]) # [50, 40, 30, 20, 10]
```

切片 `[start:stop:step]` 包含 `start`，不包含 `stop`。

### 添加、删除和修改

```python
losses = []
losses.append(0.9)
losses.append(0.6)
losses[1] = 0.55

print(losses)  # [0.9, 0.55]
```

训练时常用 `append` 保存每个 epoch 的指标：

```python
history = []

for epoch in range(3):
    loss = 1.0 / (epoch + 1)
    history.append(loss)

print(history)  # [1.0, 0.5, 0.333...]
```

## 3. 列表推导式

普通循环：

```python
squares = []
for x in range(5):
    squares.append(x ** 2)
```

列表推导式：

```python
squares = [x ** 2 for x in range(5)]
print(squares)  # [0, 1, 4, 9, 16]
```

带筛选条件：

```python
labels = [0, 1, -1, 1, 0]
valid_labels = [label for label in labels if label >= 0]
print(valid_labels)  # [0, 1, 1, 0]
```

> [!warning]
> 推导式适合简单变换。逻辑复杂时使用普通循环更易读，也更方便调试。

## 4. 元组：固定的有序序列

```python
image_shape = (3, 224, 224)
channels, height, width = image_shape

print(channels)  # 3
print(height)    # 224
```

元组不能原地修改：

```python
image_shape[0] = 1  # TypeError
```

在 NumPy 和 PyTorch 中，`.shape` 的表现类似元组。解包 Shape 是常用操作：

```python
batch_shape = (32, 3, 224, 224)
batch_size, channels, height, width = batch_shape
```

Shape 语义：

```text
[B, C, H, W] = [32, 3, 224, 224]
```

即 32 张 RGB 图片，每张高 224、宽 224。

## 5. 字典：键到值的映射

```python
config = {
    "learning_rate": 0.001,
    "batch_size": 32,
    "num_epochs": 10,
}

print(config["batch_size"])  # 32
config["batch_size"] = 64
config["weight_decay"] = 0.01
```

安全获取可能不存在的键：

```python
device = config.get("device", "cpu")
print(device)  # cpu
```

遍历字典：

```python
for key, value in config.items():
    print(key, value)
```

### 字典表示一个训练样本

```python
sample = {
    "text": "机器学习很有趣",
    "label": 1,
    "source": "manual",
}
```

### 嵌套字典表示模型输出

```python
result = {
    "prediction": 1,
    "probabilities": [0.12, 0.88],
    "metadata": {
        "model": "classifier-v1",
        "latency_ms": 8.4,
    },
}

print(result["metadata"]["latency_ms"])  # 8.4
```

## 6. 集合：去重与快速成员判断

```python
raw_labels = ["cat", "dog", "cat", "bird", "dog"]
unique_labels = set(raw_labels)

print(unique_labels)
print("cat" in unique_labels)  # True
```

集合运算：

```python
train_users = {1, 2, 3, 4}
test_users = {4, 5, 6}

overlap = train_users & test_users
all_users = train_users | test_users
only_train = train_users - test_users

print("重叠:", overlap)      # {4}
print("全部:", all_users)    # {1, 2, 3, 4, 5, 6}
print("仅训练集:", only_train) # {1, 2, 3}
```

检查训练集和测试集的用户是否重叠，是发现数据泄漏的一种简单方法。

## 7. 可变对象与复制

列表是可变对象。下面两个变量指向同一个列表：

```python
a = [1, 2, 3]
b = a
b.append(4)

print(a)  # [1, 2, 3, 4]
```

如果需要独立的浅复制：

```python
a = [1, 2, 3]
b = a.copy()
b.append(4)

print(a)  # [1, 2, 3]
print(b)  # [1, 2, 3, 4]
```

> [!warning] 浅复制
> `.copy()` 只复制最外层容器。遇到嵌套列表时，内层对象仍可能共享；后面在数据处理章节再深入讨论。

## 8. 容器与 Tensor 的边界

Python 列表适合保存少量对象和组织程序结构，但大规模数值计算应转换为 NumPy 数组或 PyTorch Tensor。

```python
import numpy as np

python_values = [1.0, 2.0, 3.0]
array = np.array(python_values)

print(array.shape)  # (3,)
print(array * 2)    # [2. 4. 6.]
```

列表的 `* 2` 是重复元素：

```python
print([1, 2, 3] * 2)  # [1, 2, 3, 1, 2, 3]
```

NumPy 数组的 `* 2` 是逐元素乘法。这一区别非常重要。

## 9. 一个小型批数据例子

```python
batch = [
    {"features": [1.0, 2.0], "label": 0},
    {"features": [3.0, 4.0], "label": 1},
    {"features": [5.0, 6.0], "label": 1},
]

features = [sample["features"] for sample in batch]
labels = [sample["label"] for sample in batch]

print(features)  # [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
print(labels)    # [0, 1, 1]
```

转成 Tensor 后：

```python
import torch

X = torch.tensor(features)
y = torch.tensor(labels)

print(X.shape)  # [3, 2]：3 个样本，每个 2 个特征
print(y.shape)  # [3]：每个样本对应 1 个类别标签
```

## 10. 常见错误

> [!bug] 索引越界
> 长度为 3 的列表，其合法正向索引只有 `0、1、2`。

> [!bug] 字典键不存在
> 确定键必然存在时使用 `d[key]`；允许缺失时使用 `d.get(key, default)`。

> [!bug] 把 `{}` 当成空集合
> `{}` 是空字典；空集合写作 `set()`。

> [!bug] 直接用列表做数值运算
> Python 列表不支持真正的逐元素数学，应转换为 NumPy 数组或 PyTorch Tensor。

## 11. 练习

### 练习 1：模型配置

创建一个字典，保存模型名、学习率、批次大小和隐藏层尺寸列表，然后打印每一项。

> [!question]- 参考答案
> ```python
> config = {
>     "model_name": "mlp",
>     "learning_rate": 0.001,
>     "batch_size": 32,
>     "hidden_sizes": [128, 64],
> }
>
> for key, value in config.items():
>     print(key, value)
> ```

### 练习 2：检查数据泄漏

给定：

```python
train_ids = [1, 2, 3, 4, 5]
test_ids = [5, 6, 7]
```

找出同时出现在训练集和测试集中的 ID。

> [!question]- 参考答案
> ```python
> overlap = set(train_ids) & set(test_ids)
> print(overlap)  # {5}
> ```

### 练习 3：追踪 Shape

下面的数据有多少个样本、每个样本多少个特征？`X.shape` 和 `y.shape` 分别是什么？

```python
batch = [
    {"features": [1, 2, 3], "label": 0},
    {"features": [4, 5, 6], "label": 1},
    {"features": [7, 8, 9], "label": 0},
    {"features": [10, 11, 12], "label": 1},
]
```

> [!question]- 参考答案
> 4 个样本，每个样本 3 个特征；`X.shape == [4, 3]`，`y.shape == [4]`。

## 12. 完成检查

- [ ] 能根据需求选择列表、元组、字典或集合。
- [ ] 能使用索引、切片、`append` 和推导式。
- [ ] 能读取嵌套字典中的值。
- [ ] 能解释引用同一列表和复制列表的差别。
- [ ] 能把一批字典样本整理为特征 Tensor 和标签 Tensor。
- [ ] 已完成三个练习。

## 下一课

[[04-函数模块与异常处理]]
