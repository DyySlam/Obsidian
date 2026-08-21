---
title: GQA、MQA 与 KV Cache
aliases: [GQA MQA与KV Cache]
tags: [AI学习, Transformer, GQA, MQA, KVCache, 推理]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# GQA、MQA 与 KV Cache

## 1. 为什么缓存 K/V

自回归生成第 $t$ 步时，过去 token 的 K/V 不会改变。若每步全部重算，重复计算严重。KV Cache 保存每层过去的 K/V，新一步只计算新 token 的 Q/K/V。

标准 MHA 每层缓存形状通常为：

$$K,V:[B,h_{\text{kv}},T,d_h]$$

缓存元素数约为：

$$2\times L\times B\times h_{\text{kv}}\times T\times d_h$$

乘以每元素字节数即可估算显存。例：$L=32,B=1,h_{kv}=8,T=4096,d_h=128$，FP16/BF16 约：

$$2\times32\times1\times8\times4096\times128\times2\approx512\text{ MiB}$$

这里还未计模型权重、激活和运行时开销。

## 2. MHA、MQA、GQA

| 方案 | Query 头 | KV 头 | 特点 |
|---|---:|---:|---|
| MHA | $h$ | $h$ | 表达充分，缓存最大 |
| MQA | $h$ | 1 | 缓存最小，多头共享一组 K/V |
| GQA | $h$ | $g,\ 1<g<h$ | 质量与效率折中 |

GQA 中若 32 个 Q 头、8 个 KV 头，则每 4 个 Q 头共享一组 K/V。注意力计算前可逻辑广播 KV，无需永久复制缓存。

## 3. Prefill 与 Decode

- Prefill：一次处理整个 prompt，矩阵较大、通常更偏算力受限。
- Decode：每步仅一个或少量 token，频繁读取权重与 KV，常更偏内存带宽受限。

连续批处理、PagedAttention、量化 KV、prefix caching 都是在提高显存利用率与服务吞吐。

## 4. 正确性检查

同一模型在 eval 模式下，分别进行完整序列前向和逐 token 缓存前向，比较每一步最后位置 logits。二者应在数值容差内一致。位置 id、RoPE offset、mask 与 batch 重排是最常见错误源。

GQA 的系统性分析见 [GQA 论文](https://arxiv.org/abs/2305.13245)。服务阶段继续见 [[AI-机器学习从0到1/08-大语言模型训练与应用/17-Prefill Decode KV Cache与推理引擎|Prefill Decode KV Cache与推理引擎]]。
