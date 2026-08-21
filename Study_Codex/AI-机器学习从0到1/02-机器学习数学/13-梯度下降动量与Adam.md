---
title: 梯度下降、动量与 Adam
aliases: [梯度下降动量与Adam]
tags: [ai课程/数学, ai课程/优化]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/02-机器学习数学完整主线|机器学习数学完整主线]]。

# 梯度下降、动量与 Adam

## 梯度下降

$$
\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t)
$$

$\eta$ 是学习率。过大可能震荡或发散，过小训练缓慢或停在平坦区域。

## Batch、SGD 与 Mini-batch

- Batch GD：每步使用全部 N 个样本，稳定但昂贵。
- SGD：每步一个样本，噪声大。
- Mini-batch：每步 B 个样本，兼顾硬件效率和梯度噪声。

若数据 `[N,D]`、batch `[B,D]`，一次 epoch 约有 $\lceil N/B\rceil$ 步。

## 动量

$$
v_t=\beta v_{t-1}+g_t,qquad
\theta_{t+1}=\theta_t-\eta v_t
$$

动量积累长期一致方向，抑制来回震荡。$\beta$ 常接近 0.9。

## Adam

一阶矩：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

二阶矩：

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

偏差修正：

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

更新：

$$
\theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Adam 为每个参数自适应缩放步长。`m,v` 与参数 Shape 相同，优化器状态通常额外占用约两份参数大小。

## AdamW

AdamW 将权重衰减与梯度更新解耦：

$$
\theta\leftarrow(1-\eta\lambda)\theta-\text{AdamStep}
$$

这与把 L2 项混入 Adam 梯度并不完全等价。Transformer 训练常用 AdamW。

## 学习率调度

- Warmup：开始阶段逐渐增大学习率。
- Step/Cosine decay：随后降低。
- Reduce on plateau：指标不改善时降低。

学习率调度必须明确按“step”还是“epoch”调用。

## 诊断

| 现象 | 可能原因 |
|---|---|
| loss 立即爆炸 | 学习率过大、输入尺度、梯度爆炸 |
| loss 缓慢不动 | 学习率过小、梯度消失、实现错误 |
| 训练好验证差 | 过拟合，不只是优化器问题 |
| 更新量远大于参数 | 学习率/梯度异常 |

## 练习

1. 梯度为 -4、参数为 2、学习率 0.1，一步 SGD 后参数是多少？
2. 一亿参数的 Adam，若参数和两个状态都用 FP32，仅这三项约多少内存？
3. Warmup 为什么对大 Transformer 常有帮助？

> [!question]- 答案
> 1. $2-0.1(-4)=2.4$。2. $3\times10^8\times4$ bytes，约 1.2 GB（未含梯度等）。3. 初始表示和矩估计不稳定，过大的早期更新容易破坏训练。

下一课：[[AI-机器学习从0到1/02-机器学习数学/14-项目-手算神经网络参数更新|项目-手算神经网络参数更新]]
