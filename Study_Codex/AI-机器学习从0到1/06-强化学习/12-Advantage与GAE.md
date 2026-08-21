---
title: Advantage 与 GAE
aliases: [Advantage与GAE]
tags: [ai课程/强化学习, ai课程/策略梯度]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# Advantage 与 GAE

## Advantage

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
$$

正值表示动作优于当前策略在该状态的平均表现。减 baseline 不改变期望 policy gradient，却显著降方差。

## TD residual

$$
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
$$

## GAE

$$
\hat A_t^{GAE(\gamma,\lambda)}
=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l}
$$

反向递推：

```python
gae=0
for t in reversed(range(T)):
    next_nonterminal=1.0-terminated[t]
    delta=rewards[t]+gamma*next_values*next_nonterminal-values[t]
    gae=delta+gamma*lam*next_nonterminal*gae
    advantages[t]=gae
```

返回 target：$R_t=\hat A_t+V(s_t)$。

## $\lambda$ 权衡

- $\lambda=0$ 接近一步 TD，低方差高偏差。
- $\lambda=1$ 接近 Monte Carlo，低偏差高方差。

常见值不是普适答案，需结合 rollout 长度、value 质量和环境调。

## Truncation

真正终止不 bootstrap；时间限制截断通常仍用最后状态 value。API 的 terminated/truncated 语义必须保留。

## 标准化

PPO 常在收集 batch 内标准化 advantages；不要标准化 returns 误改 value target，除非采用有状态 value normalization 并正确反变换。

下一课：[[AI-机器学习从0到1/06-强化学习/13-PPO|PPO]]
