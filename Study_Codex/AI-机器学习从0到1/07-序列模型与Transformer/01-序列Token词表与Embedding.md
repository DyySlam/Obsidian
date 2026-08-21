---
title: 序列、Token、词表与 Embedding
aliases: [序列Token词表与Embedding]
tags: [AI学习, Transformer, NLP, Embedding]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# 序列、Token、词表与 Embedding

## 1. 从原始文本到模型输入

模型不能直接处理文字。典型流水线是：

原始文本 → Tokenizer → token 列表 → token id → Embedding 向量 → Transformer。

以“机器学习真有趣”为例，假设分词结果为：

| token | 机器 | 学习 | 真 | 有趣 |
|---|---:|---:|---:|---:|
| id | 128 | 57 | 903 | 412 |

若批量大小 $B=2$、统一序列长度 $T=6$，输入 id 的形状是 $[B,T]=[2,6]$。短句用 PAD 补齐，过长句截断或分块。

> [!important] 三类常见特殊 token
> BOS 表示序列开始，EOS 表示结束，PAD 只为对齐批次。PAD 位置通常在 attention mask 与损失中被忽略。

## 2. 词表与未知词

词表大小记为 $V$。传统词级词表容易遇到 OOV；现代模型通常使用子词或字节级方案，使生僻词也能拆解。Tokenizer 的细节见 [[AI-机器学习从0到1/08-大语言模型训练与应用/03-BPE WordPiece与SentencePiece|BPE WordPiece与SentencePiece]]。

Token id 只是整数编号，不代表大小关系。模型用可学习矩阵

$$E\in\mathbb{R}^{V\times d_{\text{model}}}$$

查表得到向量。若 $V=32000,d=768$：

$$[B,T]=[2,6]\xrightarrow{\text{Embedding}}[B,T,d]=[2,6,768]$$

一次查表等价于 one-hot 向量乘 $E$，但实现不会真的构造巨大的 one-hot。

## 3. 位置、Segment 与输出头

仅靠 token embedding 看不到顺序，因此还需位置表示：

$$X=E_{\text{token}}+E_{\text{position}}(+E_{\text{segment}})$$

BERT 常用 token、position、segment 三者相加；现代 Decoder-only 模型常把 RoPE 施加到 Q/K，见 [[AI-机器学习从0到1/07-序列模型与Transformer/09-位置编码与RoPE|位置编码与RoPE]]。

语言模型最后把隐藏状态 $H\in\mathbb{R}^{B\times T\times d}$ 投影到词表：

$$Z=HW_{\text{vocab}}^\top,\quad Z\in\mathbb{R}^{B\times T\times V}$$

第 $t$ 个位置的 logits 用来预测下一个 token。输入和输出 embedding 可权重绑定，以减少参数。

## 4. 最小 PyTorch 例子

```python
import torch
from torch import nn

ids = torch.tensor([[1, 128, 57, 903, 412, 2]])
embedding = nn.Embedding(num_embeddings=1000, embedding_dim=64)
x = embedding(ids)
print(ids.shape, x.shape)  # [1, 6] -> [1, 6, 64]
```

## 5. 自检

- Token id 为什么不是数值特征？
- $V$ 增大对 embedding 参数量有何影响？
- PAD 不屏蔽会怎样污染注意力与损失？

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/02-RNN逐时间步计算|RNN逐时间步计算]]。
