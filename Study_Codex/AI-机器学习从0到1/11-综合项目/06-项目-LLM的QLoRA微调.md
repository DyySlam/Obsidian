---
title: 项目：LLM 的 QLoRA 微调
aliases: [项目-LLM的QLoRA微调]
tags: [AI学习, 综合项目, LLM, QLoRA]
status: reference
created: 2026-08-12
updated: 2026-08-14
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/11-综合项目完整路线|综合项目完整路线]]。

# 项目：LLM 的 QLoRA 微调

目标：用许可清晰的小型开源权重，在有限显存完成领域指令微调，并严谨比较 Base、Prompt baseline 与 QLoRA。

> [!success] 什么时候可以开始
> **必须学完：** Transformer、MiniGPT 最小闭环，以及 LLM 生命周期中的 SFT、chat template、LoRA/QLoRA 和评测。
>
> **开工自测：** 能检查 input ids/labels/loss mask；能解释 LoRA 的低秩更新；能区分 Base 与 Instruct；知道微调不适合频繁更新事实；能保存并加载 adapter。
>
> **可以边做边学：** PEFT 工具、数据配比、adapter 合并、量化部署和通用回归测试。完整门槛见 [[AI-机器学习从0到1/11-综合项目/README#D17：开源小模型 QLoRA 领域微调|D17 项目门槛]]。

## 流程

1. 确认模型许可、最大长度、chat template；
2. 数据去重并按来源划分；
3. assistant-only loss mask 抽检；
4. 加载量化基座；
5. 为 Attention/MLP 目标层注入 LoRA；
6. 小样本过拟合；
7. 正式训练和验证；
8. adapter 保存/加载；
9. 自动 + 人工评估；
10. 部署压测。

## 记录

```yaml
base_revision:
tokenizer_revision:
quantization:
lora_rank:
lora_alpha:
target_modules:
max_length:
effective_batch:
learning_rate:
train_tokens:
```

## 对照

- Base + zero-shot prompt；
- Base + few-shot prompt；
- QLoRA；
- 可选 RAG baseline。

微调擅长改变行为/格式，不一定是注入可更新事实的最佳方法。

## 验收

- [ ] template 与 tokenizer 固定版本
- [ ] labels 可视化检查
- [ ] 训练曲线无 NaN
- [ ] adapter 重新加载结果一致
- [ ] 领域集提升且通用回归可接受
- [ ] 量化后重新评估
- [ ] 报告显存、速度、成本、局限

参考：[[AI-机器学习从0到1/08-大语言模型训练与应用/13-LoRA QLoRA与全量微调|LoRA QLoRA与全量微调]]、[[AI-机器学习从0到1/08-大语言模型训练与应用/21-项目-开源小模型微调与部署|项目-开源小模型微调与部署]]。
