---
title: Seq2Seq 与 Encoder-Decoder
aliases: [Seq2Seq与Encoder-Decoder]
tags: [AI学习, Transformer, Seq2Seq]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# Seq2Seq 与 Encoder-Decoder

## 1. 任务结构

Seq2Seq 把变长输入映射为变长输出，例如翻译：

“我 爱 学习” → “I love learning”。

Encoder 读取源序列，Decoder 条件于编码结果逐步生成目标序列。

```mermaid
flowchart LR
    X["源 token [B,S]"] --> E["Encoder"]
    E --> C["上下文"]
    C --> D["Decoder"]
    Y["右移后的目标 token [B,T]"] --> D
    D --> Z["logits [B,T,V]"]
```

早期 RNN Seq2Seq 把整个输入压到固定向量 $c=h_S$，长序列容易形成信息瓶颈。Attention 让 Decoder 在每一步访问所有 Encoder 状态。

## 2. Teacher Forcing

目标序列为：

$$[\text{BOS},y_1,y_2,y_3,\text{EOS}]$$

训练输入右移一位，标签为下一 token：

| 位置 | Decoder 输入 | 预测标签 |
|---:|---|---|
| 1 | BOS | $y_1$ |
| 2 | $y_1$ | $y_2$ |
| 3 | $y_2$ | $y_3$ |
| 4 | $y_3$ | EOS |

交叉熵为：

$$\mathcal L=-\sum_t \log p(y_t\mid y_{<t},x)$$

训练时各标签已知，可并行计算目标位置；推理时下一步依赖刚生成的 token，只能自回归循环。

## 3. 推理策略

- Greedy：每步取最大概率，快但可能局部最优。
- Beam search：保留 $k$ 条候选，适合翻译等确定性任务。
- Sampling：按概率采样，可加 temperature、top-k、top-p，适合开放生成。

## 4. 三种 Mask

1. 源序列 padding mask：Encoder 不看 PAD。
2. 目标序列 padding mask：忽略目标 PAD。
3. causal mask：Decoder 位置 $t$ 不看未来 $>t$ 的目标 token。

> [!warning]
> 若训练 Decoder 时漏掉 causal mask，模型会偷看答案，训练损失异常低，推理却失败。

Transformer 的 Encoder-Decoder 结构见 [[AI-机器学习从0到1/07-序列模型与Transformer/10-Transformer Encoder|Transformer Encoder]] 与 [[AI-机器学习从0到1/07-序列模型与Transformer/11-Transformer Decoder与Causal Mask|Transformer Decoder与Causal Mask]]。
