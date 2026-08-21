---
title: Actor-Critic
aliases: [Actor-Critic]
tags: [ai课程/强化学习, ai课程/策略梯度]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Actor-Critic

## 两个组件

- Actor $\pi_\theta(a\mid s)$：选择动作。
- Critic $V_\phi(s)$ 或 $Q_\phi(s,a)$：评估。

一步 TD advantage：

$$
\delta_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
$$

Actor loss：

$$
L_\pi=-\mathbb E[\log\pi_\theta(a_t\mid s_t)\hat A_t]
$$

Critic loss：

$$
L_V=\frac12(V_\phi(s_t)-\hat R_t)^2
$$

加 entropy：$L=L_\pi+c_vL_V-c_eH$。

## Shared backbone

```text
state [B,D]
shared MLP [B,H]
policy head [B,A]
value head [B,1] → squeeze [B]
```

共享参数接收 policy/value 两项梯度；损失权重不当会冲突。

## On-policy rollout

收集 T 步 N 环境：states `[T,N,D]`，actions/rewards/values/log_probs `[T,N]`；计算 returns/advantages 后展平 `[T*N,...]` 更新。

## Bias–variance

Critic bootstrap 降低 REINFORCE 方差，但 critic 不准会引入偏差。分别监控 policy loss、value loss、explained variance、entropy 和 episodic return。

## Continuous action

Actor 输出 Gaussian 的 mean/log_std；采样动作并计算 log_prob。动作 squash（tanh）后 log-prob 需 Jacobian 修正。

下一课：[[AI-机器学习从0到1/06-强化学习/12-Advantage与GAE|Advantage与GAE]]
