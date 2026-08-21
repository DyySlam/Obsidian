---
title: PPO
aliases: [PPO]
tags: [ai课程/强化学习, ai课程/ppo]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# PPO

## 动机

同一批 on-policy 数据做多轮更新可提高样本利用，但策略变化过大会让旧数据的重要性比率失真。PPO 用 clipped surrogate 限制更新。

$$
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{old}(a_t\mid s_t)}
=\exp(\log\pi_\theta-\log\pi_{old})
$$

$$
L^{clip}=\mathbb E\left[
\min(r_t\hat A_t,clip(r_t,1-\epsilon,1+\epsilon)\hat A_t)
\right]
$$

代码通常最小化负数，并加 value loss 与 entropy bonus。

## 为什么 min

- $A>0$：不让动作概率增大超过上界继续获益。
- $A<0$：不让动作概率减小超过下界继续获益。

Clipping 不是严格 KL 约束，仍要监控 approximate KL、clip fraction 并可早停 epoch。

## 数据 Shape

N 个并行环境、T 步：

```text
obs [T,N,D]
actions/rewards/dones/values/old_log_probs [T,N]
advantages/returns [T,N]
flatten minibatch [T*N,...]
```

连续动作时 actions `[T,N,A]`，log_prob 对动作维求和后 `[T,N]`。

## 完整流程

```text
当前 policy rollout T 步
→ bootstrap last value
→ GAE advantages + returns
→ 固定 old_log_probs
→ shuffle T*N 样本，多 epoch minibatch 更新
→ actor clip loss + critic loss - entropy
→ 下一轮用新 policy 收集
```

PPO 原论文强调交互采样与 surrogate 多轮 minibatch 优化的交替。[PPO paper](https://arxiv.org/abs/1707.06347)

## 实现细节

- advantage normalize。
- gradient clipping。
- value clipping（可选且实现相关）。
- lr/clip annealing。
- observation/reward normalization。
- 正确处理 terminated/truncated。
- 固定评估策略与多 seed。

> [!warning]
> PPO 对实现细节敏感。复现实验必须记录 wrapper、奖励缩放、网络初始化、minibatch、epoch、GAE、clip、熵和最大梯度。

下一课：[[AI-机器学习从0到1/06-强化学习/14-SAC与连续动作空间|SAC与连续动作空间]]
