---
title: KNN 与朴素贝叶斯
aliases: [KNN与朴素贝叶斯]
tags: [ai课程/机器学习, ai课程/分类]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/03-经典机器学习完整流程|经典机器学习完整流程]]。

# KNN 与朴素贝叶斯

## KNN

训练阶段主要保存样本；推理时计算查询点与训练点距离，取最近 $k$ 个邻居投票或平均。

```text
X_train [N,D]
X_query [B,D]
pairwise distances [B,N]
top-k indices [B,k]
prediction [B]
```

欧氏距离：

$$
d(x,z)=\sqrt{\sum_j(x_j-z_j)^2}
$$

$k$ 小：边界灵活、方差高；$k$ 大：更平滑、偏差高。可按距离加权。

### KNN 风险

- 特征必须缩放。
- 高维距离趋同（维度灾难）。
- 推理慢、内存大。
- 类别不平衡时多数类占优势。
- 缺失和无关特征显著干扰距离。

## 朴素贝叶斯

$$
P(y\mid x)\propto P(y)P(x\mid y)
$$

条件独立假设：

$$
P(x\mid y)=\prod_{j=1}^D P(x_j\mid y)
$$

用 log 避免下溢：

$$
\log P(y\mid x)=\log P(y)+\sum_j\log P(x_j\mid y)+C
$$

### 变体

- Gaussian NB：连续特征按类高斯。
- Multinomial NB：词频/计数。
- Bernoulli NB：二值出现与否。

### 平滑

词从未在某类出现会导致概率 0，使整项乘积为 0。Laplace 平滑：

$$
P(w\mid c)=\frac{count(w,c)+\alpha}{\sum_v count(v,c)+\alpha|V|}
$$

## 对比

| | KNN | 朴素贝叶斯 |
|---|---|---|
| 训练 | 几乎无 | 估计统计量 |
| 推理 | 较慢 | 很快 |
| 假设 | 局部相似 | 条件独立/分布 |
| 高维文本 | 常困难 | 常是强基线 |

下一课：[[AI-机器学习从0到1/03-经典机器学习/07-决策树|决策树]]
