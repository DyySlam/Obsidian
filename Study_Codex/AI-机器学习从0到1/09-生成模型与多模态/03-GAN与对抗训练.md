---
title: GAN 与对抗训练
aliases: [GAN与对抗训练]
tags: [AI学习, 生成模型, GAN, 对抗训练]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# GAN 与对抗训练

Generator $G$ 把噪声映射成样本，Discriminator $D$ 判断真假：

$$\min_G\max_D\ 
\mathbb E_{x\sim p_{data}}\log D(x)+
\mathbb E_{z\sim p(z)}\log(1-D(G(z)))$$

## 1. Shape 示例

$$z[B,128]\xrightarrow{G}fake[B,3,64,64]$$
$$real/fake[B,3,64,64]\xrightarrow{D}logits[B,1]$$

## 2. 交替训练

```text
更新 D:
  real -> D -> 1
  G(z).detach() -> D -> 0

更新 G:
  G(z) -> D -> 1
```

更新 G 时不能 detach；更新 D 时 detach fake，避免无意更新 G。使用 logits 版 BCE 比先 sigmoid 再 BCE 更稳定。

## 3. 常见失败

- mode collapse：生成器只覆盖少数模式；
- D 太强：G 梯度弱；
- 训练振荡：双方目标不断变化；
- 评估只看好看的样本，掩盖覆盖不足。

对策包括谱归一化、Wasserstein/hinge loss、梯度惩罚、数据增强、EMA 与平衡更新频率。

## 4. 评估

同时检查 fidelity 与 diversity；固定随机种子生成网格，比较训练集最近邻以排查记忆。FID 等指标依赖特征提取器与样本量，报告配置和置信范围。

下一步：[[AI-机器学习从0到1/09-生成模型与多模态/04-Diffusion正向加噪与反向去噪|Diffusion正向加噪与反向去噪]]。
