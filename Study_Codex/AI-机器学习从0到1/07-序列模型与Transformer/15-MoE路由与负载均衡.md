---
title: MoE 路由与负载均衡
aliases: [MoE路由与负载均衡]
tags: [AI学习, Transformer, MoE, 路由]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# MoE 路由与负载均衡

Mixture of Experts 常把 Transformer 的 dense FFN 替换为多个专家，但每个 token 只激活少数专家，实现“总参数多、单 token 计算受控”。

## 1. Top-k 路由

对 token 隐藏状态 $x\in\mathbb{R}^d$：

$$g=\operatorname{softmax}(W_rx)\in\mathbb{R}^E$$

取分数最高的 $k$ 个专家：

$$y=\sum_{e\in\operatorname{TopK}(g)}\tilde g_e\,\operatorname{Expert}_e(x)$$

若输入 $X=[B,T,d]$，路由器先展平为 $[N,d]$，$N=BT$，输出专家分数 $[N,E]$。分发后每个专家接收数量不同的 token，处理完再按原索引合并回 $[B,T,d]$。

## 2. 容量与辅助损失

平均每个专家期望接收约 $Nk/E$ 个 token。热门专家溢出会造成丢 token、设备闲置和通信瓶颈。总损失常加入：

$$\mathcal L=\mathcal L_{\text{task}}+\lambda\mathcal L_{\text{balance}}+\beta\mathcal L_{\text{router-z}}$$

还需监控每专家 token 数、溢出率、路由熵和 all-to-all 时间，不能只看主损失。

## 3. 参数与计算的误区

“总参数 100B”不等于每 token 都做 100B 参数量的计算。部署时仍需存放或分片全部专家权重，因此显存和通信不一定轻。MoE 的收益取决于路由、并行拓扑、batch 与推理引擎。

现代案例可参考 [DeepSeek-V3 官方仓库](https://github.com/deepseek-ai/DeepSeek-V3)；架构细节应以具体模型技术报告和配置为准。

下一步项目：[[AI-机器学习从0到1/07-序列模型与Transformer/16-项目-从零训练MiniGPT|项目-从零训练MiniGPT]]。
