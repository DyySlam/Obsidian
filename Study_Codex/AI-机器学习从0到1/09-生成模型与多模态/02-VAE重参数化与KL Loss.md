---
title: VAE 重参数化与 KL Loss
aliases: [VAE重参数化与KL Loss]
tags: [AI学习, 生成模型, VAE, KL]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# VAE 重参数化与 KL Loss

VAE 让 Encoder 输出后验分布参数，而不是单点：

$$q_\phi(z|x)=\mathcal N(\mu(x),\operatorname{diag}(\sigma^2(x)))$$

## 1. 重参数化

直接采样阻断普通反向传播，于是写成：

$$\epsilon\sim\mathcal N(0,I),\quad
z=\mu+\sigma\odot\epsilon$$

随机性移到 $\epsilon$，梯度可流向 $\mu,\sigma$。代码通常预测 logvar：

```python
std = torch.exp(0.5 * logvar)
z = mu + std * torch.randn_like(std)
```

## 2. ELBO

$$\mathcal L=
\mathcal L_{\text{reconstruction}}+
\beta D_{\text{KL}}(q_\phi(z|x)\|p(z))$$

对对角高斯与 $p(z)=\mathcal N(0,I)$：

$$D_{KL}=-\frac12\sum_j(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2)$$

## 3. Shape

输入 $[B,1,28,28]$，latent dim 20：

$$Encoder\to\mu[B,20],\log\sigma^2[B,20]$$
$$z[B,20]\to Decoder\to\hat x[B,1,28,28]$$

## 4. 权衡

$\beta$ 太小：重建好但潜在空间不规整；太大：posterior collapse，$q(z|x)$ 接近先验，Decoder 忽略 z。监控 reconstruction、KL 每维、active units 和随机采样质量。

训练后：

- 重建：$x\to q(z|x)\to\hat x$；
- 生成：$z\sim\mathcal N(0,I)\to g(z)$；
- 插值：在潜在空间平滑移动。

下一步：[[AI-机器学习从0到1/09-生成模型与多模态/03-GAN与对抗训练|GAN与对抗训练]]。
