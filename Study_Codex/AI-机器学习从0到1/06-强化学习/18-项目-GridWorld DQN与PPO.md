---
title: 项目：GridWorld、DQN 与 PPO
aliases: [项目-GridWorld DQN与PPO]
tags: [ai课程/强化学习, ai课程/项目]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# 项目：GridWorld、DQN 与 PPO

## 三阶段

1. 自建 GridWorld：value iteration、Q-learning。
2. CartPole：DQN。
3. CartPole 或连续控制：PPO。

## 环境合同

实现/记录：observation space、action space、奖励、terminated、truncated、seed 和最大步数。对 reset/step 写测试。

## DQN Shape

```text
state [B,4]
Q values [B,2]
action [B]
selected Q [B]
TD target [B]
loss []
```

## PPO Shape

```text
rollout obs [T,N,4]
actions/rewards/values/log_probs [T,N]
advantages/returns [T,N]
flatten [T*N,...]
```

## 实验要求

- 随机策略 baseline。
- 至少 5 seeds。
- 学习曲线含均值和区间。
- DQN：Double、target 更新频率、buffer 大小消融。
- PPO：GAE lambda、clip、entropy、minibatch 消融。
- 录制最好与失败轨迹。

## 评估

固定 100 个独立 episode，报告 return、成功率、episode length、方差和 wall time。训练曲线不作为唯一最终指标。

## 验收

- [ ] terminated/truncated 正确。
- [ ] DQN target no_grad。
- [ ] PPO old log_probs 固定。
- [ ] 评估无训练探索/更新。
- [ ] 所有配置、seed、环境版本记录。
- [ ] 能解释从该项目到 [[AI-机器学习从0到1/08-大语言模型训练与应用/10-RLHF与PPO|RLHF与PPO]] 的概念映射。

下一模块：[[AI-机器学习从0到1/07-序列模型与Transformer/README|07-序列模型与Transformer-模块导航]]
