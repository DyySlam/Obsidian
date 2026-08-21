---
title: 特征值、特征向量与 SVD
aliases: [特征值特征向量与SVD]
tags: [ai课程/数学]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/02-机器学习数学完整主线|机器学习数学完整主线]]。

# 特征值、特征向量与 SVD

## 特征向量

若非零向量 $v$ 满足：

$$
Av=\lambda v
$$

则 $v$ 是特征向量，$\lambda$ 是对应特征值。矩阵变换后，$v$ 的方向不变，只被缩放或反向。

例：

$$
A=\begin{bmatrix}3&0\\0&1\end{bmatrix}
$$

$[1,0]^T$ 的特征值为 3，$[0,1]^T$ 的特征值为 1。

## 对称矩阵

实对称矩阵拥有实特征值和一组正交特征向量。协方差矩阵正是对称矩阵，所以 PCA 可以选择方差最大的正交方向。

## SVD

任意 $A\in\mathbb R^{m\times n}$ 可分解为：

$$
A=U\Sigma V^T
$$

```text
A       [m,n]
U       [m,r]
Σ       [r,r]
V^T     [r,n]
r ≤ min(m,n)
```

奇异值 $\sigma_1\ge\sigma_2\ge\cdots\ge0$ 衡量各方向的重要程度。

## 低秩近似

只保留前 $k$ 个奇异值：

$$
A_k=U_k\Sigma_kV_k^T
$$

它是在 Frobenius 范数意义下最好的秩 $k$ 近似。存储从 $mn$ 降为约 $k(m+n+1)$。

例：`A [1000,1000]`，若 $k=10$，原始百万参数，分解表示约 $20,010$ 个数。

## PCA 连接

中心化数据 $X_c [N,D]$ 的右奇异向量给出主成分方向。降到 $k$ 维：

$$
Z=X_cV_k
$$

```text
X_c [N,D] @ V_k [D,k] → Z [N,k]
```

## NumPy

```python
U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
X_k = U[:, :k] @ np.diag(singular_values[:k]) @ Vt[:k, :]
```

> [!warning]
> 主成分符号可以整体翻转而不改变含义；不要用向量元素符号逐项比较两个实现是否“一致”。

## 练习

1. `X [200,50]` 的紧凑 SVD 各 Shape 是什么？
2. 取前 5 个主成分后表示 Shape 是什么？
3. 奇异值接近 0 表示什么？

> [!question]- 答案
> 1. `U [200,50]`、`s [50]`、`Vt [50,50]`。2. `[200,5]`。3. 对应方向信息很少或矩阵接近秩亏。

下一课：[[AI-机器学习从0到1/02-机器学习数学/06-导数偏导数与梯度|导数偏导数与梯度]]
