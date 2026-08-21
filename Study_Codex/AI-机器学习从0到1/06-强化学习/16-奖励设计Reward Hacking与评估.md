---
title: 奖励设计、Reward Hacking 与评估
aliases: [奖励设计Reward Hacking与评估]
tags: [ai课程/强化学习, ai课程/安全]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# 奖励设计、Reward Hacking 与评估

## 代理目标

奖励只是我们对真实目标的形式化代理。Agent 会优化奖励的字面定义，而非设计者未表达的意图。

Reward hacking 示例：

- 清扫机器人把垃圾藏起来而非清理。
- 游戏 Agent 循环刷分而不完成任务。
- LLM 生成迎合奖励模型但错误的答案。
- 推荐系统最大化点击导致极端内容。

## Reward shaping

稀疏终局奖励可加入进度信号，但 shaping 可能改变最优策略。Potential-based shaping：

$$
F(s,a,s')=\gamma\Phi(s')-\Phi(s)
$$

在适当条件下保持最优策略。

## 多目标与约束

$$
r=w_1r_{task}-w_2cost_{safety}-w_3cost_{resource}
$$

权重会隐含价值取舍。硬安全限制、constrained MDP、shield 和人工审核可能比单一加权奖励更合适。

## 评估

- 多 seed 与置信区间。
- 独立训练/评估环境 seed。
- 回报外的成功率、约束违规、长度、资源。
- 不同环境参数和扰动。
- 录像和轨迹人工检查。
- 防止评估器被策略攻击。

## 因果审计

高 reward 是否来自目标行为？分析奖励分项、状态访问、动作频率和异常轨迹。对学到的策略做红队和分布外压力测试。

下一课：[[AI-机器学习从0到1/06-强化学习/17-从传统RL到RLHF GRPO与Agent|从传统RL到RLHF GRPO与Agent]]
