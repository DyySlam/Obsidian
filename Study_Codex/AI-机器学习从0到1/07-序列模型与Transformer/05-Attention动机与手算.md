---
title: Attention 动机与手算
aliases: [Attention动机与手算]
tags: [AI学习, Transformer, Attention, 手算]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Attention 动机与手算

Attention 的本质：用当前查询与一组键计算相关性，再对对应值做加权汇总。

## 1. 一个两词手算

设某个查询：

$$q=[1,0]$$

两个键和值：

$$k_1=[1,0],\quad k_2=[0,1]$$
$$v_1=[2,1],\quad v_2=[0,3]$$

点积分数：

$$s=[q\cdot k_1,q\cdot k_2]=[1,0]$$

Softmax 权重约为：

$$a=\operatorname{softmax}([1,0])=[0.731,0.269]$$

输出：

$$o=0.731v_1+0.269v_2=[1.462,1.538]$$

输出不是“选中一个词”，而是按相关度混合信息。

## 2. 矩阵写法

若有 $T_q$ 个查询、$T_k$ 个键：

$$A=\operatorname{softmax}(QK^\top),\quad O=AV$$

形状：

$$Q[T_q,d_k]\times K^\top[d_k,T_k]\to S[T_q,T_k]$$
$$A[T_q,T_k]\times V[T_k,d_v]\to O[T_q,d_v]$$

Self-Attention 中 Q/K/V 来自同一序列；Cross-Attention 中 Q 来自 Decoder，K/V 来自 Encoder。

## 3. Mask 如何进入

在 Softmax 前给不允许访问的位置加 $-\infty$：

$$A=\operatorname{softmax}(S+M)$$

被屏蔽位置指数为 0，权重也为 0。实际低精度实现常用该 dtype 可表示的极小值。

> [!important]
> Attention 权重可以帮助观察模型在聚合什么，但不能自动等同为严格的因果解释。

## 4. 复杂度

全注意力分数矩阵是 $T\times T$，时间和激活内存随长度呈 $O(T^2)$ 增长。长上下文优化围绕稀疏注意力、分块计算、FlashAttention、GQA 和 KV Cache 展开。

下一步用 Q/K/V 的投影解释“查询、索引、内容”三种角色：[[AI-机器学习从0到1/07-序列模型与Transformer/06-Query Key Value|Query Key Value]]。
