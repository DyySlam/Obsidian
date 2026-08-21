---
title: DPO 与直接偏好优化
aliases: [DPO与直接偏好优化]
tags: [AI学习, LLM, DPO, 偏好学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# DPO 与直接偏好优化

DPO 直接用 chosen/rejected 对优化策略，不显式训练奖励模型，也不在训练循环中在线 rollout。

## 1. 目标直觉

让策略相对参考模型更增加 chosen 的概率、相对减少 rejected：

$$\Delta_\theta=
\log\pi_\theta(y^+|x)-\log\pi_\theta(y^-|x)$$
$$\Delta_{\text{ref}}=
\log\pi_{\text{ref}}(y^+|x)-\log\pi_{\text{ref}}(y^-|x)$$

损失：

$$\mathcal L_{\text{DPO}}=
-\log\sigma\left(\beta(\Delta_\theta-\Delta_{\text{ref}})\right)$$

$\beta$ 控制偏离参考策略的尺度。

## 2. 序列 log probability

只累计回答 token：

$$\log\pi(y|x)=\sum_{t\in response}\log\pi(y_t|x,y_{<t})$$

长度不同会影响求和结果；实现要明确使用 sum、mean 或其他归一化，并与论文/框架保持一致。

## 3. 批量 Shape

把 chosen 和 rejected 拼成 $2B$ 个序列，一次前向：

$$ids[2B,T]\to logits[2B,T,V]\to seq\_logp[2B]$$

再拆为 $logp^+[B],logp^-[B]$，与冻结 reference 的对应 logp 组成 loss。

## 4. DPO 与 RLHF 选择

| 方面 | DPO | PPO/GRPO |
|---|---|---|
| 数据 | 固定偏好对 | 在线采样/奖励 |
| 系统复杂度 | 较低 | 较高 |
| 探索新行为 | 弱 | 强 |
| 奖励可组合 | 间接 | 直接 |
| 稳定性 | 通常较好 | 更依赖超参 |

DPO 不会修复偏好数据偏差；如果 chosen/rejected 区分依赖伪特征，模型同样会学到伪特征。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/13-LoRA QLoRA与全量微调|LoRA QLoRA与全量微调]]。
