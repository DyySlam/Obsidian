---
title: Monte Carlo 方法
aliases: [Monte Carlo方法]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Monte Carlo 方法

## 核心

不需要环境模型，等待完整 episode 后，用实际回报 $G_t$ 估计价值：

$$
V(S_t)\leftarrow V(S_t)+\alpha[G_t-V(S_t)]
$$

## 回报反向计算

```python
G=0
returns=[]
for reward in reversed(rewards):
    G=reward+gamma*G
    returns.append(G)
returns.reverse()
```

长度 T 的 rewards `[T]` 对应 returns `[T]`。

## First-visit 与 Every-visit

- First-visit：episode 内状态首次出现时更新。
- Every-visit：每次出现都更新。

两者在适当条件下都可收敛，但有限样本行为不同。

## MC Control

用 $Q(s,a)$ 回报估计，策略对 Q 做 $\epsilon$-greedy 改进。必须保持足够探索，保证相关 state-action 被访问。

## 重要性采样

Off-policy MC 用行为策略 $b$ 的数据评估目标策略 $\pi$：

$$
\rho=\prod_t\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)}
$$

长轨迹乘积方差极大，概率为 0 时无法校正。

## 偏差—方差

MC 不 bootstrap，目标在给定策略下无 bootstrap 偏差，但需等 episode 结束、方差高，不适合持续任务或极长轨迹。

下一课：[[AI-机器学习从0到1/06-强化学习/06-Temporal Difference方法|Temporal Difference方法]]
