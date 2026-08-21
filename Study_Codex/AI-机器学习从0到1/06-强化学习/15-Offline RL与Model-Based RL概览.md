---
title: Offline RL 与 Model-Based RL 概览
aliases: [Offline RL与Model-Based RL概览]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Offline RL 与 Model-Based RL 概览

## Offline RL

只用固定日志数据 $D={(s,a,r,s')}$ 学策略，不与环境在线探索。

核心困难是分布外动作：critic 从未见过某些动作，却可能高估它们，策略再利用高估造成崩溃。

方法思路：

- Behavior cloning：模仿日志策略，稳定但不超越数据。
- Behavior regularization：限制策略靠近日志分布。
- Conservative Q：压低分布外动作价值。
- Advantage-weighted regression：加权模仿高优势动作。

评估依赖覆盖度、行为策略信息、off-policy evaluation 或有限安全上线；普通随机测试集不能完全验证新策略交互结果。

## Model-Based RL

学习或已知动力学：

$$
\hat s_{t+1},\hat r_t=f_\phi(s_t,a_t)
$$

用模型规划、生成 imagined rollout 或辅助价值学习。

优点是样本效率；风险是 model bias 逐步累积，策略会利用模型错误。

## 不确定性

模型 ensemble、短 horizon rollout、惩罚高不确定区域和真实数据校正可缓解。

## 世界模型 Shape

```text
latent state [B,D]
action [B,A]
dynamics → next latent [B,D]
reward head → [B]
```

部分可观测时表示模型还需从历史推断 latent state。

下一课：[[AI-机器学习从0到1/06-强化学习/16-奖励设计Reward Hacking与评估|奖励设计Reward Hacking与评估]]
