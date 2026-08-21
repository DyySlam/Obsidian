---
title: 位置编码与 RoPE
aliases: [位置编码与RoPE]
tags: [AI学习, Transformer, 位置编码, RoPE]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# 位置编码与 RoPE

Self-Attention 若不加位置，打乱 token 顺序只会等价地打乱输出，模型无法区分“狗追猫”和“猫追狗”。

## 1. 绝对位置编码

原始 Transformer 使用正弦/余弦：

$$PE(pos,2i)=\sin\left(pos/10000^{2i/d}\right)$$
$$PE(pos,2i+1)=\cos\left(pos/10000^{2i/d}\right)$$

输入为：

$$X=E_{\text{token}}+PE$$

二者形状都为 $[B,T,d]$；位置矩阵 $[T,d]$ 会沿 batch 广播。另一种做法是学习一个位置 embedding 表，但最大长度通常在训练前确定。

## 2. RoPE 的二维旋转

Rotary Position Embedding 不直接加到 X，而是按位置旋转每对 Q/K 维度。对二维向量：

$$R_\theta=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}$$

位置 $m$ 的查询变为 $q_m'=R_{m\theta}q$，位置 $n$ 的键变为 $k_n'=R_{n\theta}k$。点积：

$$q_m'^\top k_n'=q^\top R_{(n-m)\theta}k$$

因此注意力分数自然携带相对位置信息。

## 3. Shape

若 Q/K 为 $[B,h,T,d_h]$，把最后一维两两成对：

$$[B,h,T,d_h]\to[B,h,T,d_h/2,2]$$

对每个位置和频率应用旋转后，再还原为 $[B,h,T,d_h]$。V 通常不旋转。

## 4. 长上下文外推

超过训练长度并不保证稳定。常见工程策略包括频率缩放、位置插值、调整 RoPE 基数以及在长序列上继续训练。评估不能只看“可传入长度”，还要测长文本困惑度、检索、多跳与顺序依赖、长输出稳定性，以及显存和延迟。

> [!note]
> RoPE 的原始实现与代码见 [RoFormer 官方仓库](https://github.com/ZhuiyiTechnology/roformer)。不同模型的缩放配置不可随意混用。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/10-Transformer Encoder|Transformer Encoder]]。
