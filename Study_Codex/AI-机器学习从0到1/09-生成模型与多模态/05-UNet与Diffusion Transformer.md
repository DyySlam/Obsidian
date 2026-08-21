---
title: UNet 与 Diffusion Transformer
aliases: [UNet与Diffusion Transformer]
tags: [AI学习, 生成模型, UNet, DiT, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# UNet 与 Diffusion Transformer

## 1. UNet Shape 路线

潜变量输入 $[B,4,64,64]$：

```text
stem                         [B,320,64,64]
down block                   [B,320,32,32]   save skip1
down block                   [B,640,16,16]   save skip2
mid block                    [B,1280,8,8]
up + concat skip2            [B,...,16,16]
up + concat skip1            [B,...,32,32]
up                           [B,320,64,64]
noise/velocity prediction    [B,4,64,64]
```

Skip connection 把高分辨率细节传给 Decoder；通道拼接后卷积需正确接收通道和。时间 embedding 经 MLP 注入各残差块。

文本条件常通过 Cross-Attention：

$$Q\leftarrow image\ features,\quad K,V\leftarrow text\ tokens$$

若图像特征展平为 $[B,HW,d]$、文本为 $[B,S,d_c]$，分数为 $[B,h,HW,S]$。

## 2. DiT

Diffusion Transformer 把 latent 切成 patch token：

$$[B,C,H,W]\to[B,N,d]$$

加入 timestep 与文本条件后通过 Transformer blocks，最终反投影回噪声/velocity 的空间形状。条件可用 cross-attention 或自适应归一化。

## 3. 选择

- UNet：天然层级多尺度，成熟高效；
- DiT：Transformer 规模化路线清晰，易与多模态 token 统一；
- 混合架构：卷积处理局部，Attention 处理全局。

比较时对齐参数量、训练 FLOPs、分辨率、采样器与数据，不能仅比较名称。

下一步：[[AI-机器学习从0到1/09-生成模型与多模态/06-文生图训练与推理流程|文生图训练与推理流程]]。
