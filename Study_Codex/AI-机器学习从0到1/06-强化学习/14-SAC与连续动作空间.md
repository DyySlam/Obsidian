---
title: SAC 与连续动作空间
aliases: [SAC与连续动作空间]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# SAC 与连续动作空间

## 最大熵目标

$$
J(\pi)=\mathbb E\sum_t\gamma^t[r_t+\alpha H(\pi(\cdot\mid s_t))]
$$

既追求回报也保持随机性，$\alpha$ 控制熵权重并可自动调节到目标熵。

## 组件

- 随机 actor：输出 Gaussian mean/log_std，经 reparameterization 和 tanh。
- 两个 Q critic：取 min 减少过估计。
- target critics：Polyak 更新。
- replay buffer：off-policy 复用数据。

## Target

$$
y=r+\gamma(1-d)\left[
\min_iQ_i^-(s',a')-\alpha\log\pi(a'\mid s')
\right]
$$

Critic 拟合 y；Actor 最小化：

$$
J_\pi=\mathbb E[\alpha\log\pi(a\mid s)-\min_iQ_i(s,a)]
$$

## Shape

```text
state [B,D_s]
actor mean/log_std [B,D_a]
sample action [B,D_a]
log_prob [B]
Q(s,a) [B]
```

tanh 将动作限制到 `(-1,1)`，再映射环境范围；log_prob 必须包含 tanh Jacobian 修正。

## 特点

相对 PPO，SAC off-policy、样本效率高，适合连续控制；但 critic bootstrapping、replay 分布、奖励尺度和 Q 误差带来复杂性。

下一课：[[AI-机器学习从0到1/06-强化学习/15-Offline RL与Model-Based RL概览|Offline RL与Model-Based RL概览]]
