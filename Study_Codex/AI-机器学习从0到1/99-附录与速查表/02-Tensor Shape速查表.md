---
title: Tensor Shape 速查表
aliases: [Tensor Shape速查表]
tags: [AI学习, 附录, Tensor, Shape, 速查]
status: reference
created: 2026-08-12
---

# Tensor Shape 速查表

## 约定

| 字母 | 含义 |
|---|---|
| B | batch |
| T/S | 目标/源序列长度 |
| C | 图像通道或类别，按语境 |
| H/W | 高/宽 |
| d | 隐藏维 |
| h | attention 头数 |
| $d_h$ | 每头维度 |
| V | 词表 |

## 常见层

| 操作 | 输入 | 输出 |
|---|---|---|
| Linear($d_{in},d_{out}$) | $[...,d_{in}]$ | $[...,d_{out}]$ |
| Embedding(V,d) | $[B,T]$ | $[B,T,d]$ |
| Conv2d | $[B,C_{in},H,W]$ | $[B,C_{out},H',W']$ |
| BatchNorm2d | $[B,C,H,W]$ | 同形 |
| LayerNorm(d) | $[...,d]$ | 同形 |
| GlobalAvgPool | $[B,C,H,W]$ | $[B,C]$ |
| RNN/LSTM | $[B,T,d_{in}]$ | $[B,T,d_h]$ |

卷积：

$$H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}+1\right\rfloor$$

## Attention

```text
X                    [B,T,d]
Q/K/V projection     [B,T,h*dh]
split heads          [B,h,T,dh]
QK^T                 [B,h,T,T]
weights @ V          [B,h,T,dh]
merge heads          [B,T,d]
```

Cross-Attention 的 score 为 $[B,h,T_{query},T_{key}]$。

## 语言模型

```text
ids       [B,T]
hidden    [B,T,d]
logits    [B,T,V]
labels    [B,T]
CE input  [B*T,V]
CE target [B*T]
```

## Shape 调试

1. 在每个语义边界 assert；
2. 先用小且不相等的维度，如 B=2,T=5,d=12,h=3；
3. 写出 transpose 前后含义；
4. 广播前显式检查；
5. transpose 后谨慎 view；
6. 不用“能运行”替代语义正确。
