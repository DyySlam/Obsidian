---
title: Vision Transformer
aliases: [Vision Transformer]
tags: [AI学习, Transformer, ViT, 计算机视觉, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Vision Transformer

ViT 把图像切成 patch，把每个 patch 当作一个视觉 token，再交给 Transformer Encoder。

## 1. Shape 全流程

输入 $[B,C,H,W]=[8,3,224,224]$，patch 大小 $P=16$：

$$N=\frac{H}{P}\frac{W}{P}=14\times14=196$$

每个 patch 展平维度为 $P^2C=768$。投影到 $d=768$：

| 阶段 | Shape |
|---|---|
| 输入图像 | $[8,3,224,224]$ |
| patch grid | $[8,196,768]$ |
| patch projection | $[8,196,768]$ |
| 添加 CLS | $[8,197,768]$ |
| 加位置 embedding | $[8,197,768]$ |
| 12 层 Encoder | $[8,197,768]$ |
| CLS 分类头，1000 类 | $[8,1000]$ |

用 Conv2d 实现 patchify：

```python
import torch
from torch import nn

x = torch.randn(8, 3, 224, 224)
patch = nn.Conv2d(3, 768, kernel_size=16, stride=16)
y = patch(x)                     # [8,768,14,14]
y = y.flatten(2).transpose(1, 2) # [8,196,768]
```

## 2. 分辨率变化

若从 $224^2$ 提升到 $384^2$，patch 数从 196 增到 576，Attention 矩阵从 $196^2$ 增到 $576^2$。计算与内存显著增加；绝对位置 embedding 往往需要插值。

## 3. 与 CNN 对比

CNN 内建局部性和平移相关归纳偏置；ViT 从 token 全局交互出发，通常更依赖数据规模和训练策略。现代视觉网络也经常混合卷积、窗口注意力、层级特征。

ViT 原始工作见 [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/15-MoE路由与负载均衡|MoE路由与负载均衡]]。
