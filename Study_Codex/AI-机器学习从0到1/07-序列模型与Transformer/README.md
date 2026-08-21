---
title: 07 序列模型与 Transformer-模块导航
aliases:
  - 07-序列模型与Transformer-模块导航
tags: [ai课程/transformer, ai课程/序列模型, moc]
status: reference
created: 2026-08-12
---

# 07 序列模型与 Transformer

> [!important] 主章节：先完整阅读这一篇
> [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程：从文本、逐层 Shape 到训练与推理]]
>
> 主讲义包含逐数值 Attention、完整 Shape、可运行实现、训练、生成、Causal Mask 与 KV Cache 测试。下方旧短笔记仅作术语索引。

## 参考知识卡片

- [[AI-机器学习从0到1/07-序列模型与Transformer/01-序列Token词表与Embedding|序列Token词表与Embedding]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/02-RNN逐时间步计算|RNN逐时间步计算]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/03-LSTM与GRU|LSTM与GRU]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/04-Seq2Seq与Encoder-Decoder|Seq2Seq与Encoder-Decoder]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/05-Attention动机与手算|Attention动机与手算]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/06-Query Key Value|Query Key Value]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/07-Scaled Dot-Product Attention|Scaled Dot-Product Attention]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/08-Multi-Head Attention Shape全流程|Multi-Head Attention Shape全流程]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/09-位置编码与RoPE|位置编码与RoPE]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/10-Transformer Encoder|Transformer Encoder]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/11-Transformer Decoder与Causal Mask|Transformer Decoder与Causal Mask]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/12-BERT GPT与T5|BERT GPT与T5]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/13-GQA MQA与KV Cache|GQA MQA与KV Cache]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/14-Vision Transformer|Vision Transformer]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/15-MoE路由与负载均衡|MoE路由与负载均衡]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/16-项目-从零训练MiniGPT|项目-从零训练MiniGPT]]

前置：[[AI-机器学习从0到1/04-深度学习基础/README|04-深度学习基础-模块导航]]  
下一模块：[[AI-机器学习从0到1/08-大语言模型训练与应用/README|08-大语言模型训练与应用-模块导航]]
