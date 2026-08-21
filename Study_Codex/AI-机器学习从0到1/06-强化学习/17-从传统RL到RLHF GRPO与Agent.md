---
title: 从传统 RL 到 RLHF、GRPO 与 Agent
aliases: [从传统RL到RLHF GRPO与Agent]
tags: [ai课程/强化学习, ai课程/llm]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# 从传统 RL 到 RLHF、GRPO 与 Agent

## 映射

| RL | LLM 后训练 |
|---|---|
| state | prompt + 已生成 tokens/工具结果 |
| action | 下一个 token 或工具调用 |
| policy | LLM token 分布 |
| trajectory | 完整回复/Agent rollout |
| reward | 人类偏好模型、规则验证器、环境结果 |
| episode | 一次回答或多步任务 |

生成第 t 个 token：policy logits `[B,T,V]`，采样 token `[B,T]`，每 token log_prob `[B,T]`，序列 reward 常为 `[B]`，需做信用分配。

## RLHF PPO

SFT policy 生成回答；奖励模型评分；value 估计回报；PPO 更新并用 KL 约束参考模型：

$$
r=r_{RM}-\beta KL(\pi_\theta\|\pi_{ref})
$$

## GRPO 思路

对同一 prompt 采样一组回答，用组内奖励相对基线构造 advantage，避免单独 value model 的部分成本。需要奖励在组内有区分度；组方差为 0 时没有有效学习信号。

GRPO 在 DeepSeekMath 中提出并被后续推理模型采用；具体变体、KL、长度归一化和 clipping 实现需以对应论文为准。[DeepSeekMath 官方仓库](https://github.com/deepseek-ai/deepseek-math)、[DeepSeek-R1 报告](https://arxiv.org/abs/2501.12948)

## Agent RL

工具调用进入真正多步环境：网页、代码执行、游戏或机器人。奖励可来自任务是否完成、测试是否通过、成本与安全约束。

## 关键差异

- Token 动作空间巨大且轨迹长。
- reward model 可被利用。
- 生成/推理成本高。
- 训练数据随 policy 改变。
- 安全与不可观测外部影响更重要。

下一课：[[AI-机器学习从0到1/06-强化学习/18-项目-GridWorld DQN与PPO|项目-GridWorld DQN与PPO]]
