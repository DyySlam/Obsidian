---
title: SARSA 与 Q-Learning
aliases: [SARSA与Q-Learning]
tags: [ai课程/强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# SARSA 与 Q-Learning

## SARSA：On-policy

使用实际下一动作 $a'$：

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]
$$

序列是 State–Action–Reward–State–Action。

## Q-Learning：Off-policy

$$
Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
$$

行为可 $\epsilon$-greedy 探索，target 假设下一步贪心，因此学习最优 greedy policy。

## Cliff Walking 直觉

持续 $\epsilon$ 探索时，SARSA 会把探索跌落悬崖的风险纳入当前策略价值，可能学更安全路径；Q-learning 的 target 假设下一步贪心，可能学靠悬崖的最短路径。

## 表格实现

```text
Q [num_states,num_actions]
state scalar
action scalar
next_q scalar
td_target scalar
```

```python
target=r if terminated else r+gamma*Q[next_state].max()
Q[state,action]+=alpha*(target-Q[state,action])
```

区分 terminated 和 truncated。

## Double Q 思想

max 对带噪估计有过估计偏差。用一个估计选动作、另一个估计动作值可减轻；DQN 中对应 Double DQN。

## 收敛条件

表格、有限 MDP、充分探索、适当递减步长等条件下有理论结果；神经网络函数逼近时不再直接适用。

下一课：[[AI-机器学习从0到1/06-强化学习/08-探索与利用|探索与利用]]
