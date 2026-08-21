---
title: 项目：从零训练 MiniGPT——综合验收
aliases: [项目-从零训练MiniGPT-综合验收]
tags: [AI学习, 综合项目, Transformer, MiniGPT]
status: reference
created: 2026-08-12
updated: 2026-08-14
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/11-综合项目完整路线|综合项目完整路线]]。

# 项目：从零训练 MiniGPT——综合验收

实现教程见 [[AI-机器学习从0到1/07-序列模型与Transformer/16-项目-从零训练MiniGPT|项目-从零训练MiniGPT]]。本笔记把它升级为可复现工程项目。

> [!success] 什么时候可以开始
> **必须学完：** 神经网络训练循环，以及 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。
>
> **开工自测：** 能追踪 `[B,T]→[B,T,D]→[B,T,V]`；能写出 Q/K/V Shape；能解释 causal mask、next-token Loss 和自回归生成；能让小模型过拟合一个 batch。
>
> **可以边做边学：** mixed precision、warmup、梯度累积、KV Cache 优化。完整门槛见 [[AI-机器学习从0到1/11-综合项目/README#D16：从零训练 MiniGPT|D16 项目门槛]]。

## 里程碑

1. 字符 tokenizer 版本跑通；
2. causal attention 防泄漏测试；
3. 单 batch 过拟合；
4. 完整 train/val 曲线；
5. checkpoint 无缝恢复；
6. greedy 与 sampling；
7. KV Cache 一致性；
8. API 与性能报告。

## 必做消融

| 实验 | 目的 |
|---|---|
| 无位置编码 | 验证顺序信息必要 |
| 1 head vs 4 heads | 比较容量与速度 |
| context 64 vs 256 | 长度影响 |
| 无 warmup | 观察训练稳定 |
| 无 weight decay | 观察泛化 |

## 组件测试

- embedding：$[B,T]\to[B,T,d]$；
- MHA：输入输出 $[B,T,d]$；
- logits：$[B,T,V]$；
- future token 改变不影响过去 logits；
- cached 与 uncached decode 接近；
- 保存加载后 logits 接近。

## 报告

参数量、训练 token、硬件、训练时长、tokens/s、峰值显存、train/val loss、生成样例、过拟合/重复问题。明确它是教学模型，不宣称通用知识能力。

## 验收

- [ ] 一条命令预处理、一条命令训练
- [ ] 配置和数据版本归档
- [ ] 中断恢复测试通过
- [ ] 生成有 EOS/最大长度
- [ ] API 支持 seed 与参数校验
- [ ] 全部 shape 表和模型图完整
