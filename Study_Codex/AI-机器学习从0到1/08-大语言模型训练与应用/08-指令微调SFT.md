---
title: 指令微调 SFT
aliases: [指令微调SFT]
tags: [AI学习, LLM, SFT, 后训练]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# 指令微调 SFT

Supervised Fine-Tuning 用高质量“输入 → 理想输出”示例，把 Base 模型转成会遵循指令和对话格式的模型。

## 1. 样本格式

```yaml
messages:
  - role: system
    content: 你是严谨的数学助教。
  - role: user
    content: 解释梯度下降。
  - role: assistant
    content: 梯度下降通过沿负梯度方向更新参数……
```

Chat template 转换成一个 token 序列。最常见策略只对 assistant token 计算 loss：

| 区段 | labels |
|---|---|
| system/user/角色控制符 | -100 |
| assistant 内容和终止符 | token id |

## 2. Shape

Packing 后：

$$ids[B,T],\ mask[B,T],\ labels[B,T]$$
$$logits[B,T,V]\to\mathcal L_{\text{assistant tokens}}$$

如果模板边界或 loss mask 错一位，模型可能学会输出 user 内容、无法停止或把控制 token 当普通文本。

## 3. 数据质量

覆盖：

- 单轮与多轮；
- 短答、长答、结构化输出；
- 拒答与不确定性；
- 工具调用格式；
- 多语言和目标领域；
- 易错反例与修正。

同一意图大量模板化复制会降低多样性。合成数据需要来源模型、提示、过滤和人工抽检记录。

## 4. 训练策略

学习率通常低于预训练；可全量微调或 LoRA。监控 token-level loss 之外，还要固定一组行为评估：指令遵循、事实性、格式成功率、过度拒答、领域能力与灾难性遗忘。

## 5. 多轮 Mask 检查

随机挑一条样本打印每个 token、role 和 label；确保每轮 assistant 都计损失、user 不计损失，EOS 也按设计学习。先让模型过拟合几十条样本验证管线，再扩大训练。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/09-偏好数据与奖励模型|偏好数据与奖励模型]]。
