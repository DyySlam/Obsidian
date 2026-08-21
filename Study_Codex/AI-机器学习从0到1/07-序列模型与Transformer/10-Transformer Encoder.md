---
title: Transformer Encoder
aliases: [Transformer Encoder]
tags: [AI学习, Transformer, Encoder, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Transformer Encoder

Encoder 把每个输入 token 编码为融合上下文的表示，适合分类、检索、标注和作为 Encoder-Decoder 的源端。

## 1. 单层结构

现代常见 Pre-Norm 形式：

$$X'=X+\operatorname{MHA}(\operatorname{LN}(X))$$
$$Y=X'+\operatorname{FFN}(\operatorname{LN}(X'))$$

FFN 对每个 token 独立应用：

$$\operatorname{FFN}(x)=W_2\phi(W_1x+b_1)+b_2$$

若 $d=512,d_{\text{ff}}=2048$：

$$[B,T,512]\to[B,T,2048]\to[B,T,512]$$

残差相加要求主分支输入输出形状一致。

## 2. 六层 Shape 示例

输入 $B=4,T=128,V=30000,d=512$：

| 阶段 | 输出形状 |
|---|---|
| token ids | $[4,128]$ |
| embedding + position | $[4,128,512]$ |
| Encoder Block 1 | $[4,128,512]$ |
| … Block 6 | $[4,128,512]$ |
| 句子池化 | $[4,512]$ |
| 分类头，10 类 | $[4,10]$ |

注意：层间 shape 不变不代表内容不变；每层扩大感受野并重组特征。

## 3. Padding Mask

若有效 token 为 1、PAD 为 0：

```text
[1, 1, 1, 1, 0, 0]
```

Mask 要阻止所有 query 从 PAD key 聚合信息。分类池化可用专用 CLS token、masked mean pooling 或任务定义的聚合方式。

## 4. Pre-Norm 与 Post-Norm

- Post-Norm：LN(X + sublayer(X))，接近原始论文。
- Pre-Norm：X + sublayer(LN(X))，深层训练通常更稳定。

实际模型还可能使用 RMSNorm、SwiGLU、相对位置、DropPath 等变体；分析模型时先画出张量流，不要只凭名称猜结构。

## 5. 训练任务

- Masked Language Modeling：预测被遮盖 token；
- 序列分类：情感、意图、主题；
- Token 分类：NER、词性；
- 对比学习：句向量与检索；
- Encoder-Decoder 的源序列表示。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/11-Transformer Decoder与Causal Mask|Transformer Decoder与Causal Mask]]。
