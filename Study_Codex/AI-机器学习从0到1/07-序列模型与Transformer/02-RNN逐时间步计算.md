---
title: RNN 逐时间步计算
aliases: [RNN逐时间步计算]
tags: [AI学习, Transformer, RNN, 序列模型]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# RNN 逐时间步计算

## 1. 核心思想

RNN 把过去压缩进隐藏状态。对第 $t$ 步：

$$h_t=\tanh(x_tW_{xh}+h_{t-1}W_{hh}+b_h)$$
$$y_t=h_tW_{hy}+b_y$$

若 $x_t\in\mathbb{R}^{B\times d_x}$、$h_t\in\mathbb{R}^{B\times d_h}$，则：

| 张量 | 形状 |
|---|---|
| $W_{xh}$ | $[d_x,d_h]$ |
| $W_{hh}$ | $[d_h,d_h]$ |
| $W_{hy}$ | $[d_h,d_y]$ |
| 序列输入 $X$ | $[B,T,d_x]$ |
| 全部隐藏状态 $H$ | $[B,T,d_h]$ |

## 2. 三步手算结构

设 $B=1,T=3,d_x=2,d_h=4$：

1. $x_1[1,2]$ 与 $h_0[1,4]$ 生成 $h_1[1,4]$。
2. $x_2[1,2]$ 与 $h_1[1,4]$ 生成 $h_2[1,4]$。
3. $x_3[1,2]$ 与 $h_2[1,4]$ 生成 $h_3[1,4]$。

时间步之间有依赖，无法像 Transformer 那样在训练时完全并行。

```mermaid
flowchart LR
    h0["h0 [B,dh]"] --> h1["RNN → h1"]
    x1["x1 [B,dx]"] --> h1
    h1 --> h2["RNN → h2"]
    x2["x2 [B,dx]"] --> h2
    h2 --> h3["RNN → h3"]
    x3["x3 [B,dx]"] --> h3
```

## 3. BPTT 与梯度问题

训练时把网络沿时间展开，用 Backpropagation Through Time。梯度会连续乘多个雅可比矩阵：

$$\frac{\partial h_T}{\partial h_t}=\prod_{k=t+1}^{T}\frac{\partial h_k}{\partial h_{k-1}}$$

乘积谱半径小于 1 时容易梯度消失，大于 1 时容易爆炸。常用对策：

- LSTM/GRU 门控；
- 梯度裁剪；
- 合理初始化与归一化；
- 截断 BPTT；
- 对长依赖改用 Attention。

## 4. PyTorch 形状

```python
import torch
from torch import nn

x = torch.randn(4, 10, 32)            # [B,T,dx]
rnn = nn.RNN(32, 64, batch_first=True)
all_h, last_h = rnn(x)
print(all_h.shape)   # [4,10,64]
print(last_h.shape)  # [1,4,64]，层数×方向数在最前
```

序列分类可取最后有效隐藏状态；序列标注使用每个时间步；生成任务把上一步输出作为下一步输入。

下一步：[[AI-机器学习从0到1/07-序列模型与Transformer/03-LSTM与GRU|LSTM与GRU]]。
