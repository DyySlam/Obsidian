---
title: Bellman 方程
aliases: [Bellman方程]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Bellman 方程

## 回报递推

$$
G_t=R_{t+1}+\gamma G_{t+1}
$$

价值因此可拆为即时奖励加下一状态价值。

## Bellman expectation

$$
V^\pi(s)=\sum_a\pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)[r+\gamma V^\pi(s')]
$$

$$
Q^\pi(s,a)=\mathbb E[r+\gamma\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')]
$$

## Bellman optimality

$$
V^*(s)=\max_a\mathbb E[r+\gamma V^*(s')]
$$

$$
Q^*(s,a)=\mathbb E[r+\gamma\max_{a'}Q^*(s',a')]
$$

最优策略选择最大 Q 动作。

## 一步手算

某状态动作即时奖励 2，确定转移到价值 5 的下一状态，$\gamma=0.9$：

$$
Q=2+0.9\times5=6.5
$$

若终止，bootstrap 项为 0，Q target 仅为奖励。

## Bellman error

$$
\delta=r+\gamma V(s')-V(s)
$$

TD 方法用它更新价值。函数逼近中最小化平方 TD error，但 target 也随网络变化，造成 moving target。

## 收缩性

有限折扣 MDP 中，Bellman optimality operator 在 sup norm 下是 $\gamma$-contraction，因此反复应用可收敛到唯一固定点；函数逼近、off-policy 和 bootstrap 结合时不再自动保证稳定。

下一课：[[AI-机器学习从0到1/06-强化学习/04-强化学习中的动态规划|强化学习中的动态规划]]
