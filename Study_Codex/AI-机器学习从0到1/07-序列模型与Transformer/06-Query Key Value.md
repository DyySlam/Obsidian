---
title: Query、Key、Value
aliases: [Query Key Value]
tags: [AI学习, Transformer, Attention, QKV]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Query、Key、Value

## 1. 信息检索类比

- Query：当前位置“想找什么”。
- Key：每个位置“可按什么被匹配”。
- Value：匹配后真正取回的内容。

三者不是固定语义，而是训练得到的不同线性投影视角。

给隐藏状态：

$$X\in\mathbb{R}^{B\times T\times d_{\text{model}}}$$

计算：

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V$$

单头且 $d_k=d_v=64$ 时，若 $X=[2,5,512]$：

| 操作 | 权重 | 输出 |
|---|---|---|
| $XW_Q$ | $[512,64]$ | $Q[2,5,64]$ |
| $XW_K$ | $[512,64]$ | $K[2,5,64]$ |
| $XW_V$ | $[512,64]$ | $V[2,5,64]$ |

## 2. Self 与 Cross

Self-Attention：

$$Q=XW_Q,\ K=XW_K,\ V=XW_V$$

Cross-Attention：

$$Q=H_{\text{decoder}}W_Q,\quad K=H_{\text{encoder}}W_K,\quad V=H_{\text{encoder}}W_V$$

若 Decoder 长度 $T=6$、源长度 $S=9$，注意力分数形状为 $[B,T,S]$。

## 3. 为什么不直接用 X

独立投影使“匹配空间”和“内容空间”解耦。一个词可用某些特征决定是否相关，用另一些特征提供内容。多头进一步允许不同子空间学习句法、指代、局部模式或长距离关联。

## 4. 合并投影的工程实现

为了提高矩阵乘效率，代码常一次得到 QKV：

```python
qkv = qkv_proj(x)                    # [B,T,3*h*dh]
q, k, v = qkv.chunk(3, dim=-1)
q = q.view(B, T, h, dh).transpose(1, 2)  # [B,h,T,dh]
```

线性层是否带 bias、Q/K/V 头数是否相同是架构选择。GQA/MQA 会减少 K/V 头数，见 [[AI-机器学习从0到1/07-序列模型与Transformer/13-GQA MQA与KV Cache|GQA MQA与KV Cache]]。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/07-Scaled Dot-Product Attention|Scaled Dot-Product Attention]]。
