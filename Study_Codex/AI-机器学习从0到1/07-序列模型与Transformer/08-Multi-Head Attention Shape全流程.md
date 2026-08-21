---
title: Multi-Head Attention Shape 全流程
aliases: [Multi-Head Attention Shape全流程]
tags: [AI学习, Transformer, MHA, Shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Multi-Head Attention Shape 全流程

这是 Transformer 最容易写错维度的一层。

## 1. 设定

$$B=2,\quad T=6,\quad d_{\text{model}}=512,\quad h=8,\quad d_h=64$$

必须满足 $d_{\text{model}}=h\cdot d_h$。

## 2. 从输入到输出

| 序号 | 操作 | 形状 |
|---:|---|---|
| 0 | 输入 $X$ | $[2,6,512]$ |
| 1 | QKV 线性投影 | 各 $[2,6,512]$ |
| 2 | view 拆头 | 各 $[2,6,8,64]$ |
| 3 | transpose | 各 $[2,8,6,64]$ |
| 4 | $QK^\top/\sqrt{64}$ | $[2,8,6,6]$ |
| 5 | mask + softmax | $[2,8,6,6]$ |
| 6 | weights × V | $[2,8,6,64]$ |
| 7 | transpose | $[2,6,8,64]$ |
| 8 | contiguous + reshape | $[2,6,512]$ |
| 9 | 输出投影 $W_O$ | $[2,6,512]$ |

多个头不是在 batch 维拼接，而是在特征维拼回。

## 3. 可运行实现

```python
import torch
from torch import nn
from torch.nn import functional as F

class MHA(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dh = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, causal=False):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        def split(t):
            return t.view(B, T, self.h, self.dh).transpose(1, 2)
        q, k, v = map(split, (q, k, v))       # [B,h,T,dh]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal,
            dropout_p=0.0 if not self.training else 0.1
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(y)
```

> [!warning]
> transpose 后张量通常不连续，直接 view 可能报错或产生错误理解；先 contiguous，或使用 reshape。

## 4. 参数量

标准 MHA 的 Q/K/V/输出投影约有 $4d^2$ 个权重，不随头数直接改变。头数改变每个头宽度与表示分工。

## 5. 单元测试清单

- 输入输出 shape 相同；
- 非 causal 模式与参考实现数值接近；
- causal 时改变未来 token 不影响过去位置输出；
- padding 位置权重为 0；
- 训练/评估时 dropout 行为正确。

原始 Transformer 架构来自 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/09-位置编码与RoPE|位置编码与RoPE]]。
