---
title: BERT、GPT 与 T5
aliases: [BERT GPT与T5]
tags: [AI学习, Transformer, BERT, GPT, T5]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# BERT、GPT 与 T5

## 1. 三种结构

| 家族 | 主体 | 可见上下文 | 典型预训练 | 常见用途 |
|---|---|---|---|---|
| BERT | Encoder-only | 双向 | Masked LM | 分类、抽取、检索 |
| GPT | Decoder-only | 左到右因果 | Next-token | 开放生成、LLM |
| T5 | Encoder-Decoder | 源端双向、目标因果 | span corruption | 翻译、摘要、条件生成 |

## 2. 输入输出对照

### BERT 分类

$$ids[B,T]\to H[B,T,d]\to h_{\text{CLS}}[B,d]\to logits[B,C]$$

### GPT 语言建模

$$ids[B,T]\to H[B,T,d]\to logits[B,T,V]$$

### T5 条件生成

$$source[B,S]\to H_e[B,S,d]$$
$$target[B,T]\xrightarrow{\text{causal+cross attention}}logits[B,T,V]$$

## 3. 任务匹配

- 需要固定向量或逐 token 理解：优先 Encoder。
- 需要自由续写、对话、代码生成：Decoder-only。
- 输入输出边界明确、要求强条件控制：Encoder-Decoder。

这不是绝对规则。Decoder-only 也可做分类和检索，关键是数据、目标函数、规模与部署约束。

## 4. Fine-tuning 差异

- BERT：加任务头，通常全量微调或参数高效微调。
- GPT：把任务格式化为文本，SFT 训练目标仍是 next-token。
- T5：把所有任务统一为 text-to-text。

> [!tip]
> 选择架构时先写清：输入是什么、输出是什么、是否生成、延迟预算、是否需要双向编码。模型名应排在这些约束之后。

LLM 的完整生命周期见 [[AI-机器学习从0到1/08-大语言模型训练与应用/01-LLM生命周期总览|LLM生命周期总览]]。
