---
title: LLM 分布式训练
aliases: [LLM分布式训练]
tags: [AI学习, LLM, 分布式训练, 并行]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# LLM 分布式训练

分布式的核心不是“用更多卡”，而是把权重、梯度、优化器状态、激活和计算放到能容纳且通信可承受的拓扑中。

## 1. 并行维度

| 并行 | 切分对象 | 主要通信 | 适用 |
|---|---|---|---|
| Data Parallel | batch | 梯度 all-reduce | 模型单卡放得下 |
| ZeRO/FSDP | 参数、梯度、优化器状态 | all-gather/reduce-scatter | 降低每卡状态 |
| Tensor Parallel | 层内矩阵 | 高频 collective | 单层太大 |
| Pipeline Parallel | 层 | stage 间激活 | 层数多、跨节点 |
| Sequence/Context Parallel | 序列维 | attention 相关通信 | 超长上下文 |
| Expert Parallel | 专家 | all-to-all | MoE |

可组合成多维并行，但复杂度和故障面同步上升。

## 2. 显存粗账

训练显存包括：

$$M\approx M_{\text{weights}}+M_{\text{grads}}+M_{\text{optimizer}}+
M_{\text{activations}}+M_{\text{temp}}$$

Adam 的 FP32 主权重、两个动量状态往往比低精度权重本身更贵。必须用实测 profiler 校正粗估。

## 3. 数据一致性

每个 rank 应读取不同 shard；全局 loss 按有效 token 数聚合。若各 rank 序列长度不同，简单平均 local mean 会偏。需要：

$$\mathcal L_{\text{global}}=
\frac{\sum_r \text{loss-sum}_r}{\sum_r N_{\text{valid},r}}$$

## 4. 扩展效率

强扩展：固定总工作量增加设备；弱扩展：每设备工作量固定。记录：

- tokens/s 与每卡 tokens/s；
- 计算、通信、数据等待占比；
- GPU 利用率与显存峰值；
- step time 的 P50/P95；
- checkpoint 时间与失败恢复时间。

## 5. 排错次序

1. 单进程单卡数值正确；
2. 单机多卡与单卡等效；
3. 多机网络与拓扑检查；
4. 分片保存/加载测试；
5. 故障注入与恢复；
6. 再做性能优化。

下一步进入后训练：[[AI-机器学习从0到1/08-大语言模型训练与应用/08-指令微调SFT|指令微调SFT]]。
