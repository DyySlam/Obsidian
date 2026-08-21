---
title: 数据 Packing 与预训练样本
aliases: [数据Packing与预训练样本]
tags: [AI学习, LLM, 数据, Packing]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# 数据 Packing 与预训练样本

训练成本按 token 计。Packing 的目标是减少 PAD，让固定长度窗口尽量被有效 token 填满。

## 1. 连续 token 流

多篇文档 token 化后可用 EOS 分隔：

```text
doc1 tokens, EOS, doc2 tokens, EOS, doc3 tokens, EOS
```

再切成长度 $T+1$ 的块。每块：

$$x=t_{0:T},\quad y=t_{1:T+1}$$

批量后：

$$x,y\in\mathbb{N}^{B\times T},\quad logits\in\mathbb{R}^{B\times T\times V}$$

## 2. 文档边界策略

- 允许跨文档 attention：实现简单，EOS 提示边界。
- block-diagonal mask：同一个 packed 样本内不同文档互不可见。
- 每文档独立、用 PAD：语义干净但利用率低。

选择取决于训练框架、内核与数据特性；必须在日志中记录有效 token 比例。

## 3. Packing 示例

最大长度 8，三条样本长度为 3、5、2：

```text
未 packing:
[aaa_____], [bbbbb___], [cc______]  有效 10/24

packing:
[aaa|bbbbb], [cc______]             有效 10/16
```

若是 SFT 对话，常只对 assistant 回答计算 loss。对应 labels：

```text
system/user/控制 token -> -100
assistant 内容与 EOS      -> 实际 token id
```

## 4. 位置与 Mask

多个样本打包时要决定 position id 是否在边界重置，并确保 causal/padding/document mask 与之匹配。FlashAttention 的 varlen 接口常使用累积长度而非密集 mask。

## 5. 数据加载器验收

- 解码随机样本，确认 x/y 右移正确；
- 特殊 token 与边界正确；
- loss mask 仅覆盖预期 token；
- 同一 seed 和版本产生相同样本顺序；
- 多 worker/多 rank 不重复或漏采；
- 记录 raw token、有效 token 与 padding token。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/05-Decoder-only模型预训练|Decoder-only模型预训练]]。
