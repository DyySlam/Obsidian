---
title: Temporal Difference 方法
aliases: [Temporal Difference方法]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Temporal Difference 方法

## TD(0)

每一步使用 bootstrap target：

$$
y_t=r_{t+1}+\gamma V(s_{t+1})
$$

$$
\delta_t=y_t-V(s_t)
$$

$$
V(s_t)\leftarrow V(s_t)+\alpha\delta_t
$$

终止状态 target 为 $r$；时间截断通常仍应 bootstrap。

## 与 MC/DP 比较

| | 需模型 | 等 episode | bootstrap | 方差 |
|---|---:|---:|---:|---:|
| DP | 是 | 否 | 是 | 无采样方差 |
| MC | 否 | 是 | 否 | 高 |
| TD | 否 | 否 | 是 | 较低但有偏 |

## n-step

$$
G_t^{(n)}=r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^{n-1}r_{t+n}+\gamma^nV(s_{t+n})
$$

n=1 是 TD，n 到 episode 末接近 MC。$\lambda$-return 加权组合多种 n-step。

## Eligibility trace

TD($\lambda$) 用资格迹把当前 TD error 分配给近期访问状态，改善长程信用分配。

## Deadly triad

函数逼近 + bootstrap + off-policy 同时出现可能发散。DQN 用 replay、target network 等工程手段缓解但不消除理论复杂性。

## Shape

并行 rollout：states `[T,N,D]`、rewards/dones/values `[T,N]`，returns/advantages 同为 `[T,N]`。

下一课：[[AI-机器学习从0到1/06-强化学习/07-SARSA与Q-Learning|SARSA与Q-Learning]]
