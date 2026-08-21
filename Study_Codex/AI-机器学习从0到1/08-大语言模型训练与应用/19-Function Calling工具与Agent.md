---
title: Function Calling、工具与 Agent
aliases: [Function Calling工具与Agent]
tags: [AI学习, LLM, Agent, 工具调用]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# Function Calling、工具与 Agent

Function Calling 让模型输出结构化“调用意图”，真正执行由受控程序完成。Agent 则在目标、工具结果和状态之间多轮决策。

## 1. 最小循环

```mermaid
flowchart TD
    U["用户目标"] --> L["LLM 决策"]
    L -->|回答| F["结束"]
    L -->|tool call| V["Schema + 权限校验"]
    V --> T["执行工具"]
    T --> O["结果作为 observation"]
    O --> L
```

工具定义应包含清晰名称、用途、参数 schema、单位、限制和错误语义。

## 2. 执行器职责

- JSON/schema 验证；
- 用户与资源权限；
- 参数边界和类型；
- 超时、重试、幂等键；
- 沙箱和网络限制；
- 敏感操作二次确认；
- 审计日志和结果截断。

> [!danger]
> 模型输出永远是提议，不是权限。涉及转账、删除、发布、发送消息等副作用，必须由业务策略决定是否执行。

## 3. 状态与循环控制

设置最大步数、总 token/费用、工具调用次数和 deadline。每步记录：

```yaml
step: 3
model_version: ...
tool_name: search_docs
validated_args: ...
result_digest: ...
latency_ms: ...
decision: continue
```

工具结果也可能包含注入文字；应标记为不可信数据，不允许覆盖 system/policy。

## 4. 评估

- 最终任务成功率；
- 无效/越权工具调用率；
- 平均步骤与成本；
- 参数正确率；
- 可恢复错误处理；
- 重复副作用率；
- 人工接管率。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/20-本地模型API与应用接入|本地模型API与应用接入]]。
