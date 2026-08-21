---
title: 项目：NumPy 手写线性回归与 Logistic 回归
aliases: [项目-NumPy手写线性回归与Logistic回归]
tags: [AI学习, 综合项目, NumPy, 线性回归, Logistic回归]
status: reference
created: 2026-08-12
updated: 2026-08-14
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/11-综合项目完整路线|综合项目完整路线]]。

# 项目：NumPy 手写线性回归与 Logistic 回归

目标：不依赖 sklearn 模型类，完成矩阵前向、损失、梯度、优化、评估与梯度检查。

> [!success] 什么时候可以开始
> **必须学完：** [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析]]、[[AI-机器学习从0到1/00-完整主讲义/02-机器学习数学完整主线|机器学习数学]]，以及经典机器学习中的线性/Logistic 回归。
>
> **开工自测：** 能写出 $X[N,D]@w[D,1]$ 的 Shape；能手算一步梯度下降；知道标准化只能在训练集拟合；能解释 logits、Sigmoid 与 BCE 的关系。
>
> **可以边做边学：** 有限差分梯度检查、与 sklearn 对照、模型序列化。完整门槛见 [[AI-机器学习从0到1/11-综合项目/README#D02：NumPy 手写线性回归与 Logistic 回归|D02 项目门槛]]。

## 任务 A：线性回归

$$X[n,d],\ w[d,1],\ b[1]\to\hat y[n,1]$$
$$\hat y=Xw+b,\quad
\mathcal L=\frac1n\|\hat y-y\|^2$$

梯度：

$$\nabla_w\mathcal L=\frac2nX^\top(\hat y-y),\quad
\nabla_b\mathcal L=\frac2n\sum_i(\hat y_i-y_i)$$

## 任务 B：Logistic 回归

$$z=Xw+b,\quad p=\sigma(z)$$
$$\mathcal L=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]$$

为数值稳定，优先直接用 logits 形式实现 BCE，并用 $p-y$ 推导梯度。

## 实施

1. 生成可控合成数据；
2. train/val/test 划分；
3. 只在 train 拟合标准化参数；
4. 实现 fit/predict/predict_proba；
5. 记录 loss 曲线；
6. 与 sklearn 结果对照；
7. finite difference 梯度检查；
8. 保存权重与预处理参数。

## 梯度检查

$$\frac{\partial L}{\partial w_j}\approx
\frac{L(w_j+\epsilon)-L(w_j-\epsilon)}{2\epsilon}$$

比较相对误差，不在 ReLU 不可导点或过小 $\epsilon$ 下误判。

## 验收

- [ ] 所有矩阵 shape 注释清楚
- [ ] 线性回归 MSE 明显优于均值 baseline
- [ ] 分类报告含 precision/recall/F1/AUC
- [ ] 不发生数据泄漏
- [ ] 数值梯度与解析梯度接近
- [ ] 固定 seed 可复现
- [ ] 报告失败样例和决策边界

前置：[[AI-机器学习从0到1/03-经典机器学习/03-线性回归|线性回归]]、[[AI-机器学习从0到1/03-经典机器学习/04-Logistic回归与Softmax回归|Logistic回归与Softmax回归]]、[[AI-机器学习从0到1/02-机器学习数学/07-链式法则雅可比与计算图|链式法则雅可比与计算图]]。
