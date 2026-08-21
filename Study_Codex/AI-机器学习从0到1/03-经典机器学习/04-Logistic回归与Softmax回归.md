---
title: Logistic 回归与 Softmax 回归
aliases: [Logistic回归与Softmax回归]
tags: [ai课程/机器学习, ai课程/分类]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/03-经典机器学习完整流程|经典机器学习完整流程]]。

# Logistic 回归与 Softmax 回归

## 二分类 Logistic 回归

$$
z=Xw+b,qquad p(y=1\mid x)=\sigma(z)=\frac1{1+e^{-z}}
$$

```text
X [N,D] @ w [D,1] + b → logits z [N,1]
sigmoid(z) → probabilities [N,1]
threshold → predictions [N]
```

对数几率是线性的：

$$
\log\frac p{1-p}=w^Tx+b
$$

## 二元交叉熵

$$
L=-\frac1N\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]
$$

稳定实现直接输入 logits。单样本梯度有简洁形式：

$$
\frac{\partial L}{\partial z}=p-y
$$

若真实 $y=1$、预测 $p=0.2$，梯度为 -0.8，会推动 logit 增大。

## 决策边界

阈值 0.5 等价于 $w^Tx+b=0$ 的线性边界。阈值应根据误报/漏报代价、容量和校准选择，不固定为 0.5。

## 多分类 Softmax 回归

$$
Z=XW+b
$$

```text
X [N,D]
W [D,C]
b [C]
logits Z [N,C]
probabilities [N,C]
labels [N]
```

$$
p_{ic}=\frac{e^{z_{ic}}}{\sum_{k=1}^Ce^{z_{ik}}}
$$

先对每行减最大 logit 保持稳定。预测类别是 `argmax(axis=1)`。

## 参数解释

二分类中 $e^{w_j}$ 是特征增加一单位对应的 odds 倍数，但只在其他特征固定、编码和模型假设成立时解释。强共线会让单个系数不稳定。

## 类别不平衡

- 使用 class weight 或重采样。
- 关注 PR-AUC、Recall、Precision，而非只看 Accuracy。
- 在验证集选阈值。
- 概率需检查校准。

## 练习

`X [64,20]`、5 分类，权重、logits、labels 各 Shape？参数量？

> [!question]- 答案
> `W [20,5]`、`b [5]`、logits `[64,5]`、labels `[64]`；参数量 $20\times5+5=105$。

下一课：[[AI-机器学习从0到1/03-经典机器学习/05-损失正则化与偏差方差|损失正则化与偏差方差]]
