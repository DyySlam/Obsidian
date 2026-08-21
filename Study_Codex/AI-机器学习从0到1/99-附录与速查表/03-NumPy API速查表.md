---
title: NumPy API 速查表
aliases: [NumPy API速查表]
tags: [AI学习, 附录, NumPy, API, 速查]
status: reference
created: 2026-08-12
---

# NumPy API 速查表

## 创建与形状

```python
np.array(data)
np.zeros((2, 3)); np.ones((2, 3))
np.arange(0, 10, 2); np.linspace(0, 1, 5)
x.shape; x.ndim; x.dtype; x.size
x.reshape(2, -1); x.transpose(1, 0); x.T
np.expand_dims(x, axis=0); np.squeeze(x)
```

## 索引

```python
x[1:4]
x[:, 0]
x[x > 0]
x[[0, 2, 4]]
```

基本切片常返回 view，高级/布尔索引常返回 copy；修改前用 np.shares_memory 检查或显式 copy。

## 组合与计算

```python
np.concatenate([a, b], axis=0)
np.stack([a, b], axis=0)
a @ b
np.sum(x, axis=0, keepdims=True)
np.mean(x, axis=0)
np.argmax(x, axis=-1)
np.where(cond, a, b)
np.clip(x, lo, hi)
```

## 线性代数

```python
np.linalg.solve(A, b)   # 优于 inv(A) @ b
np.linalg.lstsq(X, y, rcond=None)
np.linalg.svd(X)
np.linalg.eigh(A)       # 对称矩阵
np.linalg.norm(x)
```

## 随机数

```python
rng = np.random.default_rng(42)
rng.normal(size=(3, 4))
rng.integers(0, 10, size=5)
rng.permutation(10)
```

优先显式 Generator，避免隐式全局随机状态。

## 易错

- 星号是逐元素，@ 是矩阵乘；
- axis 代表被压缩/操作的轴；
- 整数数组不能无损接收浮点结果；
- 广播从末尾维对齐；
- NaN 比较要用 np.isnan；
- 训练统计只在 train 上计算。
