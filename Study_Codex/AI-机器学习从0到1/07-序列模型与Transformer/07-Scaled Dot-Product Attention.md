---
title: Scaled Dot-Product Attention
aliases: [Scaled Dot-Product Attention]
tags: [AI学习, Transformer, Attention, 数学]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Scaled Dot-Product Attention

Transformer 使用：

$$\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V$$

## 1. 为什么除以 $\sqrt{d_k}$

若 Q、K 各维独立、均值 0、方差 1，点积是 $d_k$ 项之和，方差约为 $d_k$。维度越大，分数幅度越大，Softmax 越容易饱和，梯度变小。除以 $\sqrt{d_k}$ 使分数量级更稳定。

## 2. 批量形状全流程

取 $B=2,h=8,T_q=5,T_k=7,d_h=64$：

| 步骤 | 形状 |
|---|---|
| Q | $[2,8,5,64]$ |
| K | $[2,8,7,64]$ |
| $K^\top$ | $[2,8,64,7]$ |
| scores | $[2,8,5,7]$ |
| mask 广播后 | $[2,1,5,7]$ 或可广播形状 |
| weights | $[2,8,5,7]$ |
| V | $[2,8,7,64]$ |
| 输出 | $[2,8,5,64]$ |

Softmax 沿最后一维 $T_k$ 做，因此每个 query、每个 head 对所有 key 的权重和为 1。

## 3. 稳定实现

```python
import math
import torch

def attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights
```

生产训练优先使用框架的 scaled_dot_product_attention，让后端选择内存高效内核。手写版本用于理解和单元测试。

## 4. 常见错误

- Softmax 维度写错；
- bool mask 的 True/False 语义与 API 相反；
- causal mask 和 padding mask 广播错位；
- 混合精度下手写极小常数溢出；
- 把 attention dropout 用在推理阶段。

下一步把多个头拆分再合并：[[AI-机器学习从0到1/07-序列模型与Transformer/08-Multi-Head Attention Shape全流程|Multi-Head Attention Shape全流程]]。
