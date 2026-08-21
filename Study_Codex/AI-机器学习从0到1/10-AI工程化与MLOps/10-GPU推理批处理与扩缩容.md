---
title: GPU 推理、批处理与扩缩容
aliases: [GPU推理批处理与扩缩容]
tags: [AI学习, MLOps, GPU, 批处理, 扩缩容]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/10-AI工程化与MLOps完整流程|AI 工程化与 MLOps 完整流程]]。

# GPU 推理、批处理与扩缩容

## 1. 动态批处理

把短时间窗口内 shape 相近的请求合并，提高矩阵计算效率。代价是排队延迟：

$$latency=queue+preprocess+inference+postprocess$$

批越大吞吐通常越高，但单请求尾延迟可能上升。

## 2. 变长输入

按长度分桶减少 padding；LLM 用 continuous batching，以 token 预算调度 prefill/decode。CV 可按分辨率分桶或规范化输入尺寸。

## 3. 扩缩容指标

仅看 CPU/GPU 利用率常太晚。可组合：

- 队列长度/最老请求等待；
- 活跃 token 或像素预算；
- KV Cache/显存水位；
- P95 延迟与 SLO miss；
- 请求率和预测到达量。

冷启动包含容器调度、权重下载、加载和编译，需预热副本或缓存。

## 4. 容量规划

若单实例满足 SLO 的吞吐为 $q$，峰值请求率 $\lambda$，目标利用率 $u<1$：

$$instances\ge\left\lceil\frac{\lambda}{qu}\right\rceil$$

真实系统要用输入/输出长度分布压测，而非平均请求。

## 5. 降级

高负载时可限流、降低最大输出、切小模型、关闭昂贵工具、异步处理或返回缓存；降级必须显式、可观测，不能悄悄损害关键安全流程。

下一步：[[AI-机器学习从0到1/10-AI工程化与MLOps/11-数据漂移模型漂移与监控|数据漂移模型漂移与监控]]。
