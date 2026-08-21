---
title: MDP、策略、价值与回报
aliases: [MDP策略价值与回报]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# MDP、策略、价值与回报

## MDP

$$
\mathcal M=(\mathcal S,\mathcal A,P,R,\gamma)
$$

Markov 性：给定当前状态，下一状态分布不再依赖更早历史：

$$
P(s_{t+1}\mid s_t,a_t,history)=P(s_{t+1}\mid s_t,a_t)
$$

若 observation 不满足 Markov 性，问题更接近 POMDP，可用历史、belief 或 RNN 表示。

## 策略

随机策略 $\pi(a\mid s)$；确定性策略 $a=\mu(s)$。策略概率对离散动作沿动作轴和为 1。

## 状态价值

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]
$$

## 动作价值

$$
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]
$$

二者关系：

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
$$

## Advantage

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

表示动作相对策略平均水平有多好；对 $a\sim\pi$，期望 advantage 为 0。

## GridWorld 例

每步 -1，到目标终止。较短路径回报更高。若 $\gamma=1$，3 步到达回报 -3，5 步为 -5；奖励已经编码“越快越好”。

## On-policy 与 Off-policy

- On-policy：学习当前产生数据的策略，如 SARSA、PPO。
- Off-policy：可使用其他行为策略数据，如 Q-learning、DQN、SAC。

Off-policy 更能复用数据，但需处理分布偏差。

下一课：[[AI-机器学习从0到1/06-强化学习/03-Bellman方程|Bellman方程]]
