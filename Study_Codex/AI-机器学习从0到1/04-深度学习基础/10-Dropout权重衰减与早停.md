---
title: Dropout、权重衰减与早停
aliases: [Dropout权重衰减与早停]
tags: [ai课程/深度学习, ai课程/正则化]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# Dropout、权重衰减与早停

## Dropout

训练时独立保留概率 $q=1-p$：

$$
y=\frac{m\odot x}{q},\qquad m_i\sim Bernoulli(q)
$$

反向同一 mask，推理时不丢弃。必须用 `model.train()`/`model.eval()` 切换。

```python
layer=nn.Dropout(p=0.2)
```

CNN、RNN、Attention 的 Dropout 位置与结构不同；不是越大越好。

## 权重衰减

AdamW/SGD 每步收缩参数，限制权重规模。通常不对 bias、LayerNorm/RMSNorm 的缩放和偏移做 decay，需参数分组。

## 早停

监控验证指标，保存最佳 Checkpoint；连续 `patience` 次无改善停止。

```text
epoch → train → validate → 若改善保存 best
                    └→ 未改善计数达到 patience → stop
```

定义：指标方向、最小改善 `min_delta`、patience、warmup 和是否恢复 best 权重。

## 数据增强

从保持标签语义的变换产生更多训练视图，是重要正则化。增强只用于训练；验证和测试使用确定性预处理。

## 诊断选择

- train/val 都差：先解决欠拟合/优化，不急着加正则。
- train 好 val 差：增加数据、增强、weight decay、dropout 或减小模型。
- val 波动大：扩大验证集、多 seed、平滑只用于展示。

下一课：[[AI-机器学习从0到1/04-深度学习基础/11-PyTorch Dataset与DataLoader|PyTorch Dataset与DataLoader]]
