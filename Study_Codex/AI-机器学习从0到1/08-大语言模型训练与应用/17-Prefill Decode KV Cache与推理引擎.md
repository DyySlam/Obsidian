---
title: Prefill、Decode、KV Cache 与推理引擎
aliases: [Prefill Decode KV Cache与推理引擎]
tags: [AI学习, LLM, 推理引擎, KVCache, 部署]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# Prefill、Decode、KV Cache 与推理引擎

## 1. 两阶段

### Prefill

输入 prompt $[B,T]$，一次计算所有 token，建立各层 KV Cache，并输出最后位置 logits。关注 TTFT（time to first token）。

### Decode

每步输入新 token $[B,1]$，读取历史 KV，输出 $[B,1,V]$，再采样。关注 TPOT（time per output token）和 inter-token latency。

## 2. KV Cache 显存

$$M_{\text{KV}}=
2LBh_{kv}Td_h\times bytes$$

服务并发让 $B$ 变成同时活跃序列数。长上下文、长输出和 MHA 都会快速放大缓存，因此调度器必须管理 token 预算，而不只是请求数。

## 3. 推理引擎关键技术

- Continuous batching：请求动态加入/离开 batch；
- Paged KV：非连续页管理，降低碎片；
- Prefix caching：复用相同前缀；
- Chunked prefill：避免长 prompt 长时间阻塞 decode；
- Tensor/Pipeline parallel：分摊大模型；
- Speculative decoding：小模型提议，大模型验证；
- Quantization：降低权重带宽与显存。

## 4. 服务指标

| 指标 | 含义 |
|---|---|
| TTFT | 首 token 等待 |
| TPOT | 后续每 token 时间 |
| tokens/s | 总吞吐或每请求速度 |
| P50/P95/P99 | 尾延迟 |
| goodput | 满足 SLO 的有效吞吐 |
| cache hit | 前缀/提示缓存命中 |

吞吐与单请求延迟通常有权衡。压测需覆盖短/长 prompt、短/长输出、并发阶梯与取消请求。

## 5. 一致性与安全

固定 model revision、tokenizer、chat template、量化配置和 sampling seed。设置最大输入/输出、请求超时、显存水位与熔断。流式输出断开后必须及时回收 KV 页。

概念基础回看 [[AI-机器学习从0到1/07-序列模型与Transformer/13-GQA MQA与KV Cache|GQA MQA与KV Cache]]；应用接入见 [[AI-机器学习从0到1/08-大语言模型训练与应用/20-本地模型API与应用接入|本地模型API与应用接入]]。
