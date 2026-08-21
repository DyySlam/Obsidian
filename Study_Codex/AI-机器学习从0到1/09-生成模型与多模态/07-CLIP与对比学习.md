---
title: CLIP 与对比学习
aliases: [CLIP与对比学习]
tags: [AI学习, 多模态, CLIP, 对比学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# CLIP 与对比学习

CLIP 类模型把图像和文本映射到共享空间，使匹配图文相似，不匹配图文相离。

## 1. Shape

$$images[B,3,H,W]\xrightarrow{image\ encoder}I[B,d]$$
$$tokens[B,T]\xrightarrow{text\ encoder}T[B,d]$$

L2 归一化后：

$$S=\frac{IT^\top}{\tau}\in\mathbb{R}^{B\times B}$$

对角线是 batch 内正样本，其他是负样本。损失常对 image→text 与 text→image 两个方向的交叉熵取平均。

## 2. 手工例子

$B=3$ 时，相似度矩阵：

$$
\begin{bmatrix}
4.1&0.3&-0.2\\
0.5&3.8&0.1\\
-0.4&0.2&4.5
\end{bmatrix}
$$

标签为 $[0,1,2]$。增大有效 batch 能提供更多负样本；分布式训练通常 all-gather 各卡 embedding，必须保证图文顺序一致。

## 3. 推理用途

- 图搜文/文搜图；
- zero-shot 分类：把类别写成文本 prompt；
- 多模态去重与过滤；
- 文生图的文本/图像对齐信号；
- VLM 的视觉 Encoder 初始化。

## 4. 风险

网页图文配对噪声、社会偏差和语言覆盖会进入 embedding。相似度不是事实性判断，也不代表用户偏好。检索评估应按领域、语言和长尾类别分层。

下一步：[[AI-机器学习从0到1/09-生成模型与多模态/08-视觉语言模型的图像Token流程|视觉语言模型的图像Token流程]]。
