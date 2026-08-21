---
title: Prompt、采样与结构化输出
aliases: [Prompt采样与结构化输出]
tags: [AI学习, LLM, Prompt, 采样, 结构化输出]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# Prompt、采样与结构化输出

## 1. Prompt 是接口契约

一个稳健 prompt 通常包含：

- 角色与目标；
- 输入边界；
- 必须遵守的约束；
- 允许使用的证据；
- 输出 schema；
- 无法完成时的行为；
- 少量高价值示例。

Prompt 不是安全边界。权限、schema、资源限制必须由程序执行。

## 2. 采样参数

温度：

$$p_i=\operatorname{softmax}(z_i/\tau)$$

$\tau<1$ 更集中，$\tau>1$ 更随机。Top-k 只保留最高 k 个 token；top-p 保留累计概率达到 p 的最小集合。生成策略需按任务选：

| 任务 | 建议 |
|---|---|
| 抽取/分类/工具参数 | 低随机性、结构约束 |
| 创意写作 | 合理 temperature/top-p |
| 数学/代码搜索 | 多样采样 + 验证器 |

重复惩罚可能损害代码、数字和必须重复的格式，需单独评估。

## 3. 结构化输出

优先让推理系统依据 JSON Schema 做受约束解码，再由程序解析与验证：

```json
{
  "type": "object",
  "required": ["answer", "confidence"],
  "properties": {
    "answer": {"type": "string"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1}
  }
}
```

解析失败应有限次数重试；业务代码仍要校验值域、权限与语义，不能只验证 JSON 语法。

## 4. Prompt 版本化

记录 prompt_id、模板版本、模型版本、采样参数和评估结果。改变 system prompt 等同于改变程序，应走测试和发布流程。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/17-Prefill Decode KV Cache与推理引擎|Prefill Decode KV Cache与推理引擎]]。
