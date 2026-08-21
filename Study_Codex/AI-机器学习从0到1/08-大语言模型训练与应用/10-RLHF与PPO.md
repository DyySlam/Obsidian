---
title: RLHF 与 PPO
aliases: [RLHF与PPO]
tags: [AI学习, LLM, RLHF, PPO, 强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# RLHF 与 PPO

是的，大语言模型后训练中确实有强化学习的影子：模型是策略，已生成 token 是状态的一部分，下一个 token 是动作，整段回答获得奖励。你提前学习 [[AI-机器学习从0到1/06-强化学习/README|06-强化学习-模块导航]] 是合理的。

## 1. LLM 到 RL 的映射

| RL 概念 | LLM |
|---|---|
| 状态 $s_t$ | prompt + 已生成 token |
| 动作 $a_t$ | 下一个 token |
| 策略 $\pi_\theta$ | 语言模型概率 |
| 轨迹 | 完整回答 |
| 奖励 | RM 分数、规则、安全惩罚 |
| 参考策略 | 通常为 SFT 模型 |

环境转移基本由“把 token 追加到上下文”决定，主要难点是长动作序列、稀疏序列奖励和巨大动作空间。

## 2. PPO clipped objective

概率比：

$$r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}
{\pi_{\theta_{\text{old}}}(a_t|s_t)}$$

目标：

$$L^{\text{clip}}=
\mathbb E_t\left[
\min(r_tA_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t)
\right]$$

还常加入 value loss、entropy bonus 与对参考模型的 KL 惩罚。

## 3. 一轮 RLHF

1. 从 prompt batch 采样 response；
2. 奖励模型打分，叠加格式/安全/长度规则；
3. 计算与 reference policy 的逐 token KL；
4. value model 估值；
5. GAE 计算 advantages/returns；
6. 对 rollout 做若干 PPO minibatch 更新；
7. 监控 reward、KL、clip fraction、entropy、value error；
8. 定期人工和能力回归评估。

Shape 示例：

$$ids[B,T],\ logp[B,T],\ values[B,T],\ advantages[B,T]$$

仅 response token 参与 policy loss，prompt/PAD 由 mask 排除。

## 4. 为什么需要 KL

只追求奖励模型分数可能偏离自然语言分布或利用奖励漏洞。KL 约束：

$$R'=R-\beta\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})$$

$\beta$ 太大几乎不学习，太小则策略漂移；可依据目标 KL 自适应。

PPO 原始算法见 [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)。下一步看减少 value/RM 依赖的推理优化：[[AI-机器学习从0到1/08-大语言模型训练与应用/11-GRPO可验证奖励与推理训练|GRPO可验证奖励与推理训练]]。
