---
title: LSTM 与 GRU
aliases: [LSTM与GRU]
tags: [AI学习, Transformer, LSTM, GRU]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# LSTM 与 GRU

## 1. LSTM 的记忆通道

LSTM 同时维护隐藏状态 $h_t$ 与细胞状态 $c_t$。令 $u_t=[x_t;h_{t-1}]$：

$$f_t=\sigma(W_fu_t+b_f),\quad i_t=\sigma(W_iu_t+b_i)$$
$$\tilde c_t=\tanh(W_cu_t+b_c),\quad o_t=\sigma(W_ou_t+b_o)$$
$$c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t$$
$$h_t=o_t\odot\tanh(c_t)$$

遗忘门 $f_t$ 决定保留多少旧记忆，输入门 $i_t$ 决定写入多少新信息，输出门 $o_t$ 决定暴露多少状态。

若输入 $[B,T,32]$、隐藏维 $64$，输出仍为 $[B,T,64]$，最终 $h_n,c_n$ 均为 $[\text{层数}\times\text{方向数},B,64]$。

## 2. GRU 的简化

GRU 合并了细胞状态和隐藏状态：

$$z_t=\sigma(W_z[x_t;h_{t-1}])$$
$$r_t=\sigma(W_r[x_t;h_{t-1}])$$
$$\tilde h_t=\tanh(W_h[x_t;r_t\odot h_{t-1}])$$
$$h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t$$

| 对比 | LSTM | GRU |
|---|---|---|
| 状态 | $h_t,c_t$ | $h_t$ |
| 门数量 | 3 | 2 |
| 参数与计算 | 较多 | 较少 |
| 经验选择 | 长依赖、成熟基线 | 小数据、轻量基线 |

## 3. 可变长度批次

PAD 后直接计算会浪费算力，还可能让最后状态落在 PAD 上。PyTorch 可用 pack_padded_sequence；更简单的做法是依据真实长度索引最后有效位置。

```python
import torch
from torch import nn

x = torch.randn(8, 20, 128)
lstm = nn.LSTM(128, 256, num_layers=2,
               batch_first=True, dropout=0.1)
y, (h, c) = lstm(x)
print(y.shape)  # [8,20,256]
print(h.shape)  # [2,8,256]
```

## 4. 训练与推理

- 分类：最后有效状态 → 线性层 → 类别 logits。
- 序列标注：每步隐藏状态 → 线性层。
- 自回归生成：训练可 teacher forcing；推理必须使用自己刚生成的 token，因而可能出现 exposure bias。

> [!note]
> 门控缓解但没有消除长距离、串行计算与信息瓶颈问题，这些问题推动了 [[AI-机器学习从0到1/07-序列模型与Transformer/05-Attention动机与手算|Attention动机与手算]]。
