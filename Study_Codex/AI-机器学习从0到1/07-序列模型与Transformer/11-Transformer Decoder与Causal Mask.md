---
title: Transformer Decoder 与 Causal Mask
aliases: [Transformer Decoder与Causal Mask]
tags: [AI学习, Transformer, Decoder, CausalMask, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Transformer Decoder 与 Causal Mask

Decoder-only Transformer 是现代大语言模型的核心：第 $t$ 个位置只能使用 $1\ldots t$ 的信息，预测第 $t+1$ 个 token。

## 1. 因果掩码

$T=4$ 时，允许访问矩阵为：

$$
\begin{bmatrix}
1&0&0&0\\
1&1&0&0\\
1&1&1&0\\
1&1&1&1
\end{bmatrix}
$$

转换为加性 mask 后，允许位置加 0，禁止位置加 $-\infty$。Softmax 后上三角权重为 0。

## 2. 单个 Decoder Block

Decoder-only 的 Pre-Norm 流程：

$$X_1=X+\operatorname{CausalMHA}(\operatorname{LN}(X))$$
$$X_2=X_1+\operatorname{MLP}(\operatorname{LN}(X_1))$$

完整 Encoder-Decoder 的 Decoder 还会在两者中间增加 Cross-Attention：

$$X_c=X_1+\operatorname{CrossAttn}(\operatorname{LN}(X_1),H_{\text{enc}})$$

## 3. 训练 Shape 全流程

设 $B=2,T=5,V=10000,d=256,L=6$：

| 阶段 | Shape |
|---|---|
| 输入 ids | $[2,5]$ |
| embedding | $[2,5,256]$ |
| 6 个 Decoder Block | $[2,5,256]$ |
| vocab projection | $[2,5,10000]$ |
| labels | $[2,5]$ |

右移关系：

```text
input : [BOS, 我, 爱, 机器, 学习]
label : [我,   爱, 机器, 学习, EOS]
```

交叉熵把 logits 展平为 $[B\cdot T,V]$，labels 为 $[B\cdot T]$，PAD 标签设为 ignore_index。

## 4. 训练并行，生成串行

训练时有完整目标序列，但 causal mask 防止偷看，因此所有位置可以一次计算。推理时未来 token 尚不存在：

1. 对 prompt 做一次 prefill；
2. 取最后位置 logits；
3. 采样一个 token；
4. 追加 token 并更新 KV Cache；
5. 直到 EOS 或最大长度。

## 5. 防泄漏测试

复制一条序列，只修改第 4 个 token；在 eval 模式下比较前 3 个位置的输出。若 causal mask 正确，它们应保持一致。这个测试比“损失能下降”更可靠。

下一步比较三种主流范式：[[AI-机器学习从0到1/07-序列模型与Transformer/12-BERT GPT与T5|BERT GPT与T5]]。
