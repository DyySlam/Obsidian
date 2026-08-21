---
title: NumPy 广播、索引与随机数
aliases:
  - 07-NumPy广播索引与随机数
tags:
  - ai课程/python
  - ai课程/numpy
  - ai课程/第3周
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# NumPy 广播、索引与随机数

## 学习目标

- 掌握基本索引、切片、布尔掩码和整数数组索引。
- 能从右向左判断两个 Shape 是否可以广播。
- 使用广播完成特征标准化、加偏置和批量距离计算。
- 使用现代随机数生成器创建可复现实验。
- 正确打乱并切分训练集、验证集和测试集。

前置：[[06-NumPy数组与向量化]]  
关联：[[AI-机器学习从0到1/03-经典机器学习/02-数据划分预处理与数据泄漏|数据划分预处理与数据泄漏]]、[[AI-机器学习从0到1/10-AI工程化与MLOps/02-配置日志与随机种子|配置日志与随机种子]]  
模块导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

## 1. 基本索引

```python
import numpy as np

x = np.array([
    [10, 11, 12, 13],
    [20, 21, 22, 23],
    [30, 31, 32, 33],
])

print(x[1, 2])    # 22
print(x[0])       # [10 11 12 13]
print(x[:, 1])    # [11 21 31]
print(x[0:2, 1:3])
```

把 Shape 写出来：

| 表达式 | 输出 Shape | 解释 |
|---|---|---|
| `x` | `[3,4]` | 完整矩阵 |
| `x[1,2]` | `[]` | 一个标量 |
| `x[0]` | `[4]` | 删除行轴，取一行 |
| `x[0:1]` | `[1,4]` | 切片保留行轴 |
| `x[:,1]` | `[3]` | 删除列轴，取一列 |
| `x[:,1:2]` | `[3,1]` | 切片保留列轴 |

> [!important]
> `x[:,1]` 与 `x[:,1:2]` 元素相同但 Shape 不同。需要矩阵运算时，是否保留长度为 1 的轴会直接影响广播结果。

## 2. 布尔掩码

```python
scores = np.array([0.2, 0.8, 0.55, 0.1])
mask = scores >= 0.5

print(mask)          # [False  True  True False]
print(scores[mask])  # [0.8  0.55]
```

可直接写：

```python
positive_scores = scores[scores >= 0.5]
```

组合条件必须使用逐元素逻辑运算符，并加括号：

```python
selected = scores[(scores >= 0.5) & (scores < 0.9)]
```

- `&`：逐元素且。
- `|`：逐元素或。
- `~`：逐元素非。

不能用 Python 的 `and`、`or` 判断整个数组，因为“一个多元素数组整体是真是假”通常没有唯一含义。

### 过滤无效值

```python
values = np.array([1.0, np.nan, 3.0, np.inf])
valid_mask = np.isfinite(values)
clean = values[valid_mask]

print(clean)  # [1. 3.]
```

## 3. 整数数组索引

```python
labels = np.array([10, 11, 12, 13, 14])
indices = np.array([4, 0, 2])

selected = labels[indices]
print(selected)  # [14 10 12]
```

它常用于按随机索引打乱多个对齐数组：

```python
X = np.array([[1], [2], [3], [4]])
y = np.array([10, 20, 30, 40])
permutation = np.array([2, 0, 3, 1])

X_shuffled = X[permutation]
y_shuffled = y[permutation]
```

必须对 `X` 和 `y` 使用同一个排列，否则特征和标签会错位。

## 4. 广播的核心规则

广播允许不同 Shape 的数组进行逐元素计算，而不需要手动复制数据。

判断规则：从两个 Shape 的最右侧维度开始向左比较。每一对维度必须满足至少一个条件：

1. 两个维度相等；或
2. 其中一个维度是 `1`；或
3. 某一侧没有该维度，可视作 `1`。

### 可以广播

```text
[32, 128]
      [128]
→[32, 128]
```

逐维比较：`128=128`；第二个数组缺少左侧维度，相当于 `1`，可以扩展到 `32`。

```text
[8, 3, 32, 32]
   [3,  1,  1]
→[8, 3, 32, 32]
```

通道均值 `[3,1,1]` 可以用于整个图像批次。

### 不可以广播

```text
[32, 128]
 [32]
```

从右侧比较得到 `128` 对 `32`，既不相等也没有 `1`，因此失败。

要对每个样本加一个不同标量，应把 `[32]` 变为 `[32,1]`：

```text
[32,128]
[32,  1]
→[32,128]
```

## 5. 广播例子一：线性层偏置

```python
XW = np.array([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])  # [2,3]

bias = np.array([0.1, 0.2, 0.3])  # [3]
output = XW + bias
```

Shape：

```text
XW       [2,3]
bias       [3] ≈ [1,3]
output   [2,3]
```

同一个偏置向量被加到每个样本行上，但 NumPy 通常不会真的构造一个重复的 `[2,3]` 偏置副本。

## 6. 广播例子二：特征标准化

给定训练数据 $X\in\mathbb{R}^{N\times D}$：

$$
X_{scaled}=\frac{X-\mu}{\sigma+\epsilon}
$$

```python
X_train = np.array([
    [1.0, 10.0, 100.0],
    [2.0, 20.0, 120.0],
    [3.0, 30.0, 140.0],
    [4.0, 40.0, 160.0],
])

mean = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)
X_scaled = (X_train - mean) / (std + 1e-8)

print(mean.shape)      # (1, 3)
print(std.shape)       # (1, 3)
print(X_scaled.shape)  # (4, 3)
```

Shape：

```text
X_train   [4,3]
mean      [1,3]  → 沿样本轴广播
std       [1,3]  → 沿样本轴广播
X_scaled  [4,3]
```

> [!danger] 数据泄漏
> `mean` 和 `std` 只能用训练集计算。验证集、测试集和线上输入必须复用训练集统计量，不能各自重新计算。否则模型会间接获得评估数据的信息。

## 7. 广播例子三：批量欧氏距离

有 $N=3$ 个二维样本和 $K=2$ 个中心点，希望得到所有样本到所有中心的距离。

```python
X = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [0.0, 2.0],
])  # [N,D] = [3,2]

centers = np.array([
    [0.0, 0.0],
    [1.0, 1.0],
])  # [K,D] = [2,2]

differences = X[:, None, :] - centers[None, :, :]
squared_distances = np.sum(differences ** 2, axis=2)
distances = np.sqrt(squared_distances)

print(differences.shape)       # [3,2,2]
print(squared_distances.shape) # [3,2]
print(distances.shape)         # [3,2]
```

Shape 全流程：

```text
X                       [N,D] = [3,2]
X[:,None,:]           [N,1,D] = [3,1,2]
centers                  [K,D] = [2,2]
centers[None,:,:]      [1,K,D] = [1,2,2]
差值广播               [N,K,D] = [3,2,2]
沿 D 求和                 [N,K] = [3,2]
开平方                    [N,K] = [3,2]
```

这就是 K-Means、KNN 和许多批量相似度计算的基础模式。

## 8. 随机数与随机状态

现代 NumPy 推荐显式创建生成器：

```python
rng = np.random.default_rng(seed=42)

uniform = rng.random((2, 3))
normal = rng.normal(loc=0.0, scale=1.0, size=(2, 3))
integers = rng.integers(low=0, high=10, size=5)
```

只要算法、NumPy 版本与调用顺序等条件一致，相同 seed 可复现相同随机序列：

```python
rng_a = np.random.default_rng(42)
rng_b = np.random.default_rng(42)

print(np.array_equal(rng_a.normal(size=5), rng_b.normal(size=5)))
# True
```

> [!important]
> 设置随机种子不是让每个随机操作都得到同一个值，而是让整条伪随机序列可以重现。修改调用次数或顺序，后续结果也会变化。

## 9. 随机打乱与数据切分

```python
def train_validation_split(X, y, validation_ratio=0.2, seed=42):
    if len(X) != len(y):
        raise ValueError("X 与 y 的样本数必须一致")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio 必须位于 0 和 1 之间")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    validation_size = max(1, round(len(X) * validation_ratio))

    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]

    return (
        X[train_indices],
        X[validation_indices],
        y[train_indices],
        y[validation_indices],
    )
```

如果 `X.shape=[100,20]`、`y.shape=[100]`、验证比例为 `0.2`：

```text
X_train [80,20]
X_val   [20,20]
y_train [80]
y_val   [20]
```

> [!warning]
> 这个简单实现不处理类别分层、同一用户/病人的分组、时间顺序等现实约束。真实项目应根据数据生成机制选择随机、分层、分组或时间切分。

## 10. 随机初始化与 mini-batch

初始化线性层权重：

```python
rng = np.random.default_rng(42)
in_features = 20
out_features = 5

weight = rng.normal(
    loc=0.0,
    scale=0.01,
    size=(in_features, out_features),
)
```

每个 epoch 创建新的数据顺序：

```python
def iterate_minibatches(X, y, batch_size, rng):
    indices = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch_indices = indices[start : start + batch_size]
        yield X[batch_indices], y[batch_indices]
```

对于 `X [103,20]`、`batch_size=32`：

```text
batch 1 X [32,20]
batch 2 X [32,20]
batch 3 X [32,20]
batch 4 X [ 7,20]
```

除非主动丢弃，否则最后一个 batch 可能较小。训练代码不应把 batch size 写死在 `reshape` 中。

## 11. 数值稳定性

### 避免除以零

标准差可能为 0：

```python
epsilon = 1e-8
X_scaled = (X - mean) / (std + epsilon)
```

### 稳定计算 Softmax

朴素写法 `np.exp(logits)` 可能溢出。先减去每行最大值：

```python
def softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=-1, keepdims=True)


logits = np.array([
    [1000.0, 1001.0, 1002.0],
    [1.0, 2.0, 3.0],
])
probabilities = softmax(logits)

print(probabilities.shape)              # [2,3]
print(probabilities.sum(axis=1))        # [1. 1.]
```

每个样本的概率总和为 1。

## 12. 常见错误

> [!bug] `and`/`or` 用于 NumPy 数组
> 使用 `&`、`|`、`~`，并为每个条件加括号。

> [!bug] 广播成功但语义错误
> 代码能运行不代表轴对齐符合意图。运算前写出每个 Shape 和轴的语义。

> [!bug] X 和 y 分别打乱
> 两次随机排列会破坏样本标签对应关系。生成一次索引，同时应用于所有对齐数组。

> [!bug] 用全数据计算标准化参数
> 先划分数据，只在训练集上拟合预处理统计量。

> [!bug] 假设 seed 保证跨设备完全一致
> 算法、库版本、并行策略和硬件都可能影响严格复现。seed 是必要条件，但不总是充分条件。

## 13. 练习

### 练习 1：广播判断

判断下列 Shape 是否可以广播，并写出结果 Shape：

1. `[16,32]` 与 `[32]`
2. `[16,32]` 与 `[16]`
3. `[16,32]` 与 `[16,1]`
4. `[8,3,224,224]` 与 `[3,1,1]`

> [!question]- 答案
> 1. 可以，结果 `[16,32]`。
> 2. 不可以；右侧 `32` 与 `16` 冲突。
> 3. 可以，结果 `[16,32]`。
> 4. 可以，结果 `[8,3,224,224]`。

### 练习 2：标准化

把验证集 `X_val` 用训练集 `X_train` 的逐特征均值和标准差标准化，写出代码和所有中间 Shape。

> [!question]- 参考答案
> ```python
> mean = X_train.mean(axis=0, keepdims=True)  # [1,D]
> std = X_train.std(axis=0, keepdims=True)    # [1,D]
> X_val_scaled = (X_val - mean) / (std + 1e-8)  # [N_val,D]
> ```

### 练习 3：最近中心

使用本章的批量距离结果 `distances [N,K]`，通过 `np.argmin` 找出每个样本最近的中心编号，并预测输出 Shape。

> [!question]- 参考答案
> ```python
> nearest_center = np.argmin(distances, axis=1)
> ```
> 输出为 `[N]`，每个样本得到一个中心索引。

## 14. 完成检查

- [ ] 能区分会删除轴的整数索引与会保留轴的切片。
- [ ] 能正确编写布尔掩码。
- [ ] 能从右向左判断广播是否合法。
- [ ] 能追踪批量距离计算的所有 Shape。
- [ ] 能用同一排列同步打乱特征和标签。
- [ ] 能解释为什么评估数据不能拟合标准化参数。
- [ ] 已完成三个练习。

## 下一课

[[08-Pandas数据读取与清洗]]
