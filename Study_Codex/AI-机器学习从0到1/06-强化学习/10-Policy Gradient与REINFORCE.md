---
title: Policy Gradient 与 REINFORCE
aliases: [Policy Gradient与REINFORCE]
tags: [ai课程/强化学习, ai课程/策略梯度]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Policy Gradient 与 REINFORCE

## 直接优化策略

$$
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[G_0]
$$

Policy gradient theorem：

$$
\nabla J=\mathbb E[\nabla_\theta\log\pi_\theta(a_t\mid s_t)Q^\pi(s_t,a_t)]
$$

REINFORCE 用 Monte Carlo return 替代 Q：

$$
L_{policy}=-\frac1T\sum_t\log\pi_\theta(a_t\mid s_t)G_t
$$

最小化负号形式等价于增大高回报动作概率、降低负回报动作概率。

## 离散动作 Shape

```text
states [T,D]
logits [T,A]
Categorical sample actions [T]
log_probs [T]
returns [T]
loss []
```

动作必须由训练策略采样；用 argmax 采集会丢探索且不能按同一分布解释。

## Baseline

减去只依赖状态的 baseline 不改变期望梯度但降方差：

$$
L=-\sum_t\log\pi(a_t\mid s_t)(G_t-b(s_t))
$$

用 $V(s)$ 作为 baseline 就得到 advantage actor-critic 思路。

## Return 标准化

batch 内标准化 advantage 常改善尺度，但会改变有限 batch 更新，需记录实现。不要跨 episode 错误混合时间结构。

## 局限

On-policy、样本效率低、回报方差高、长程信用分配难。优点是适合随机策略和连续动作，并直接优化期望回报。

下一课：[[AI-机器学习从0到1/06-强化学习/11-Actor-Critic|Actor-Critic]]
