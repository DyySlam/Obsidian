---
title: GRPO、可验证奖励与推理训练
aliases: [GRPO可验证奖励与推理训练]
tags: [AI学习, LLM, GRPO, 强化学习, 推理]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# GRPO、可验证奖励与推理训练

Group Relative Policy Optimization 对同一 prompt 采样一组回答，用组内相对奖励构造优势，避免单独训练与策略同规模的 critic。

## 1. 组内优势

对 prompt $x$ 采样 $G$ 个回答，奖励为 $r_1,\ldots,r_G$：

$$A_i=\frac{r_i-\operatorname{mean}(r)}
{\operatorname{std}(r)+\epsilon}$$

若奖励为 $[1,1,0,0]$，前两个回答获得正优势，后两个获得负优势。若组内奖励完全相同，则几乎没有学习信号。

## 2. 策略目标

GRPO 家族通常仍使用重要性比率、裁剪与参考策略 KL。概念式：

$$\mathbb E_i\left[
\min(\rho_iA_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i)
-\beta KL_i
\right]$$

具体实现可能在 token 归一化、KL 估计、裁剪和重要性采样层面不同，复现时必须对齐论文与代码版本。

## 3. 可验证奖励

适合答案可自动检查的任务：

- 数学：最终答案、符号等价、证明检查器；
- 代码：隔离沙箱中的测试用例；
- 结构化输出：schema 验证；
- 工具任务：最终环境状态是否达成。

奖励设计应区分格式正确、过程合法、最终答案正确，避免仅从字符串模式取巧。代码执行需资源限制和安全隔离。

## 4. 训练流水线

$$prompts[B]\xrightarrow{\text{sample }G}responses[B,G,T]$$
$$\xrightarrow{\text{verifier}}rewards[B,G]\to advantages[B,G]$$
$$\xrightarrow{\text{policy update}}\theta'$$

监控正确率之外，还应看 pass@k、响应长度、奖励方差、组内全同率、KL、熵、格式失败和验证器漏洞。

## 5. 与 PPO 的联系

两者都是 on-policy 或近似 on-policy 的策略优化，都会面对 rollout 成本和训练不稳定。GRPO 的关键变化是组内相对基线，不意味着“没有强化学习”或“无需参考策略”。

方法来源可阅读 [DeepSeekMath 官方仓库与论文入口](https://github.com/deepseek-ai/deepseek-math)；推理模型案例见 [DeepSeek-R1 论文](https://arxiv.org/abs/2501.12948)。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/12-DPO与直接偏好优化|DPO与直接偏好优化]]。
