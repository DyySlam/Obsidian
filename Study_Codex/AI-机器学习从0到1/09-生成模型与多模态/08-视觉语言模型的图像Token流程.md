---
title: 视觉语言模型的图像 Token 流程
aliases: [视觉语言模型的图像Token流程]
tags: [AI学习, 多模态, VLM, 图像Token, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# 视觉语言模型的图像 Token 流程

VLM 的关键是把视觉特征对齐到语言模型能消费的 token 表示。

## 1. 典型路线

$$image[B,3,224,224]\xrightarrow{ViT}F[B,196,1024]$$
$$F\xrightarrow{projector}V[B,196,4096]$$

文本 embedding：

$$T[B,S,4096]$$

拼接或按占位符插入：

$$X=[T_{\text{before}};V;T_{\text{after}}]
\in\mathbb{R}^{B\times(S+196)\times4096}$$

随后进入因果 LLM，输出 logits $[B,S+196+T_{out},Vocab]$。训练 labels 通常只覆盖 assistant 文本 token，图像 token 和 prompt 位置设为 -100。

## 2. 图像 token 数

更高分辨率会产生更多 patch。常见压缩方法：

- pooling/resampler；
- query tokens；
- patch merging；
- 动态切片与缩略图；
- 多尺度/区域选择。

token 越多，视觉细节更充分，但 Attention 和 KV Cache 成本更高。

## 3. 对齐阶段

1. 冻结视觉 Encoder 与 LLM，只训练 projector；
2. 图文/描述数据做模态对齐；
3. 多模态指令微调；
4. 可选偏好优化与安全对齐；
5. OCR、图表、空间关系、幻觉专项评估。

## 4. 常见错误

- 图像占位符数量与视觉 token 不一致；
- 不同长宽比 position 编码处理错误；
- 把图像 padding 当有效 token；
- 文本模板与训练时不一致；
- 仅凭语言先验回答，未真正使用图像。

可用“替换/遮挡图像后答案是否变化”做模态依赖测试。下一步：[[AI-机器学习从0到1/09-生成模型与多模态/09-多模态数据对齐与指令微调|多模态数据对齐与指令微调]]。
