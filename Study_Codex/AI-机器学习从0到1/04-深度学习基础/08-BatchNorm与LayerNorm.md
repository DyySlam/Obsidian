---
title: BatchNorm 与 LayerNorm
aliases: [BatchNorm与LayerNorm]
tags: [ai课程/深度学习, ai课程/归一化]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# BatchNorm 与 LayerNorm

## 通用公式

$$
\hat x=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}},qquad y=\gamma\hat x+\beta
$$

差异在于沿哪些轴计算 $\mu,\sigma$。

## BatchNorm

CNN 输入 `[B,C,H,W]`，每个通道跨 `[B,H,W]` 统计，输出 Shape 不变。训练使用当前 batch 统计并更新 running statistics；推理使用累计统计。

```text
input [B,C,H,W]
mean/var [C]
gamma/beta [C]
output [B,C,H,W]
```

小 batch、分布式设备间 batch 或训练/部署分布差异会影响稳定性。推理前必须 `model.eval()`。

## LayerNorm

Transformer 隐藏状态 `[B,T,D]`，通常对每个 token 的最后 D 维归一化：

```text
input [B,T,D]
mean/var [B,T,1]
gamma/beta [D]
output [B,T,D]
```

它不依赖其他样本，训练推理规则一致，适合序列和变长 batch。

## Pre-Norm 与 Post-Norm

```text
Pre-Norm:  x + Sublayer(LN(x))
Post-Norm: LN(x + Sublayer(x))
```

现代深 Transformer 常采用 Pre-Norm 改善梯度路径，但具体模型也使用 RMSNorm 等变体。

## RMSNorm

只按均方根缩放，不减均值：

$$
RMS(x)=\sqrt{\frac1D\sum_jx_j^2+\epsilon}
$$

## 常见错误

- 训练/推理模式未切换。
- LayerNorm 的 `normalized_shape` 与最后维不一致。
- 把 batch 轴纳入 LayerNorm。
- 冻结模型参数却忘记 BatchNorm running stats 仍可更新。

下一课：[[AI-机器学习从0到1/04-深度学习基础/09-残差连接|残差连接]]
