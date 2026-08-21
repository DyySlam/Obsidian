---
title: AutoEncoder 与潜在空间
aliases: [AutoEncoder与潜在空间]
tags: [AI学习, 生成模型, AutoEncoder, 潜在空间]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# AutoEncoder 与潜在空间

AutoEncoder 学习压缩后重建输入：

$$z=f_\theta(x),\quad \hat x=g_\phi(z)$$

## Shape 示例

MNIST 输入 $[B,1,28,28]$：

```text
Flatten             [B,784]
Linear + ReLU       [B,256]
Linear              [B,32]   <- latent z
Linear + ReLU       [B,256]
Linear + Sigmoid    [B,784]
Reshape             [B,1,28,28]
```

二值化像素可用 BCE；连续像素可用 MSE 或更符合任务的重建损失：

$$\mathcal L_{\text{rec}}=\frac1B\sum_i\|x_i-\hat x_i\|^2$$

## 潜在空间

瓶颈迫使模型提取有助重建的因素，但普通 AE 的潜在空间不一定连续、可采样。对两个编码向量插值：

$$z(\alpha)=(1-\alpha)z_1+\alpha z_2$$

解码结果是否平滑，可作为表示结构的观察实验。

## 卷积 AutoEncoder

图像可用 stride convolution 下采样：

$$[B,3,64,64]\to[B,64,32,32]\to[B,128,16,16]\to[B,4,8,8]$$

Decoder 用上采样+卷积恢复。转置卷积可能产生棋盘格，可比较 nearest/bilinear upsample + convolution。

## 局限

- 只优化重建可能学到恒等映射；
- 潜在分布有空洞，随机采样效果差；
- 过强 Decoder 会忽略 bottleneck；
- 像素 MSE 往往产生模糊平均。

这推动了带分布约束的 [[AI-机器学习从0到1/09-生成模型与多模态/02-VAE重参数化与KL Loss|VAE重参数化与KL Loss]]。
