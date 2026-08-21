---
title: Decoder-only 模型预训练
aliases: [Decoder-only模型预训练]
tags: [AI学习, LLM, 预训练, Decoder]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# Decoder-only 模型预训练

## 1. 目标函数

对序列 $x_1,\ldots,x_T$：

$$p(x_{1:T})=\prod_{t=1}^{T}p(x_t\mid x_{<t})$$

负对数似然：

$$\mathcal L=-\frac{1}{N_{\text{valid}}}\sum_{b,t:m_{bt}=1}
\log p_\theta(x_{b,t+1}\mid x_{b,\le t})$$

损失应按有效 token 归一化，而不是把 PAD 当样本。

## 2. Shape 与参数

取 $B=8,T=2048,d=1024,V=50000$：

$$ids[8,2048]\to H[8,2048,1024]\to logits[8,2048,50000]$$

logits 激活非常大。框架通常融合线性投影与交叉熵，或分块计算，避免长时间保存完整 FP32 概率。

粗略参数组成：

- embedding：$Vd$；
- 每层 Attention：约 $4d^2$；
- 每层 dense FFN：约 $2dd_{\text{ff}}$，门控 FFN 通常更多；
- LayerNorm/RMSNorm 与 bias：相对较少。

## 3. 训练步骤

1. 取 token batch；
2. causal forward；
3. 计算有效 token 平均 loss；
4. 混合精度反向；
5. 梯度同步/累积；
6. 梯度裁剪；
7. optimizer 与 scheduler step；
8. 记录吞吐、loss、grad norm；
9. 周期性验证和保存。

## 4. 关键监控

| 指标 | 异常信号 |
|---|---|
| train/val loss | 突增、停滞、差距扩大 |
| perplexity $e^\mathcal L$ | 仅在相同 tokenizer/数据定义下比较 |
| grad norm | 爆炸、长期为 0 |
| tokens/s | 数据或通信瓶颈 |
| MFU | 硬件利用粗指标 |
| expert/load | MoE 路由失衡 |

> [!warning]
> 不同 tokenizer、词表或数据集上的 perplexity 不能直接横向排名。

## 5. 小规模验证顺序

先在单卡小 batch 过拟合几十个样本，再做短训练检查 loss 曲线，最后才扩到多卡。规模化不能修复 shape、mask 或数据错误，只会把错误放大。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/06-混合精度梯度累积与Checkpoint|混合精度梯度累积与Checkpoint]]。
