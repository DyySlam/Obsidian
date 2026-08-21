---
title: 神经元、激活函数与 MLP
aliases: [神经元激活函数与MLP]
tags: [ai课程/深度学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# 神经元、激活函数与 MLP

## 神经元

$$
z=w^Tx+b,qquad h=\phi(z)
$$

没有非线性时，多层线性变换仍等价于一层线性变换：$W_1W_2$ 可合并。

## 激活函数

| 激活 | 公式/特点 | 风险 |
|---|---|---|
| ReLU | $\max(0,x)$ | 负区梯度 0，dead ReLU |
| LeakyReLU | 负区保留小斜率 | 需选斜率 |
| Sigmoid | 输出 `(0,1)` | 饱和、非零中心 |
| Tanh | 输出 `(-1,1)` | 饱和 |
| GELU | 平滑门控 | 计算略复杂，Transformer 常见 |
| SiLU | $x\sigma(x)$ | 平滑，现代网络常见 |

分类隐藏层通常不使用 Softmax；Softmax 只在输出解释概率时使用，CrossEntropyLoss 接 logits。

## MLP

```python
from torch import nn
model=nn.Sequential(
    nn.Linear(20,64), nn.ReLU(),
    nn.Linear(64,32), nn.ReLU(),
    nn.Linear(32,3),
)
```

Shape：

```text
X [B,20]
Linear 20→64 [B,64]
ReLU [B,64]
Linear 64→32 [B,32]
ReLU [B,32]
logits [B,3]
```

参数量：$(20\times64+64)+(64\times32+32)+(32\times3+3)=3523$。

## 输出层

- 回归：通常线性输出 `[B,1]`。
- 二分类：一个 logit `[B]` + BCEWithLogitsLoss。
- 多分类：C logits `[B,C]` + CrossEntropyLoss。
- 多标签：C 独立 logits `[B,C]` + BCEWithLogitsLoss。

## 宽度与深度

宽度控制单层表示容量，深度组合层级特征。容量增加同时提高拟合能力和过拟合/优化难度。

下一课：[[AI-机器学习从0到1/04-深度学习基础/03-前向传播逐层手算|前向传播逐层手算]]
