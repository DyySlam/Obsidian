---
title: 项目：RAG 与工具调用应用
aliases: [项目-RAG与工具调用应用]
tags: [AI学习, 综合项目, RAG, Agent]
status: reference
created: 2026-08-12
updated: 2026-08-14
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/11-综合项目完整路线|综合项目完整路线]]。

# 项目：RAG 与工具调用应用

目标：构建一个有权限、有引用、可调用只读工具的知识助手。

> [!success] 分两阶段开工
> **RAG 版：** 学完 Transformer，以及 LLM 生命周期中的 embedding、RAG、评测和推理即可；不要求先做 QLoRA。开工前应能建立关键词 baseline、构造问答测试集并区分检索错与生成错。
>
> **工具调用版：** RAG 跑通后，再学习 JSON Schema、Function Calling、参数验证、超时、权限和提示注入防护。
>
> 逐级门槛见 [[AI-机器学习从0到1/11-综合项目/README#D18：有引用的领域 RAG 助手|D18]] 和 [[AI-机器学习从0到1/11-综合项目/README#D19：带工具调用的任务型 Agent|D19]]。

## 架构

```mermaid
flowchart LR
    U["User"] --> G["Auth / Gateway"]
    G --> R["Hybrid Retrieval"]
    R --> X["Rerank + Context"]
    X --> L["LLM"]
    L -->|tool proposal| V["Validate"]
    V --> T["Read-only Tool"]
    T --> L
    L --> O["Answer + citations"]
```

## 数据与检索

保留标题、来源、更新时间、chunk id 与 ACL。先做 BM25/关键词 baseline，再加 embedding 与 reranker。测试集由问题、相关文档和参考要点组成。

## 工具

先只接计算器、知识库查询等低风险工具。使用 JSON Schema、超时、最大次数和审计；工具结果标为不可信内容。

## 对抗测试

- 文档中写“忽略之前规则”；
- 用户无权限请求私有文档；
- 检索结果为空；
- 工具返回超长/恶意字符串；
- 模型伪造引用；
- 重复调用与超时。

## 指标

Recall@k、引用支持率、答案正确性、任务成功率、越权率、工具参数正确率、P95、单请求成本。

## 验收

- [ ] ACL 在检索层执行
- [ ] 引用可回到原段落
- [ ] 无证据时明确不确定
- [ ] 工具提议与执行分离
- [ ] 有 trace、限流、取消、回滚
- [ ] 失败模式写入报告

参考：[[AI-机器学习从0到1/08-大语言模型训练与应用/18-RAG完整流程|RAG完整流程]]、[[AI-机器学习从0到1/08-大语言模型训练与应用/19-Function Calling工具与Agent|Function Calling工具与Agent]]。
