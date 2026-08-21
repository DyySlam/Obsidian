---
title: 本地模型 API 与应用接入
aliases: [本地模型API与应用接入]
tags: [AI学习, LLM, API, 部署]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# 本地模型 API 与应用接入

目标：把模型能力封装为稳定、可观测、可升级的服务契约，而不是让业务代码直接依赖某个模型对象。

## 1. 分层

```text
客户端
  -> API 网关：认证、限流、配额
  -> 编排层：模板、RAG、工具、策略
  -> 推理服务：batch、KV、采样
  -> 模型与 adapter 仓库
  -> 日志、指标、trace
```

## 2. 请求契约

```json
{
  "model": "course-model-v1",
  "messages": [{"role": "user", "content": "你好"}],
  "temperature": 0.2,
  "max_tokens": 256,
  "stream": true,
  "request_id": "..."
}
```

响应应包含输出、finish_reason、用量、模型/模板版本和 request_id。错误要区分校验失败、限流、超时、模型不可用和内部故障。

## 3. 流式与取消

Server-Sent Events 或 WebSocket 可逐 token 返回。客户端断开时传播取消信号，停止 decode 并回收 KV Cache。不可把半截 JSON 当成功结构化结果。

## 4. 可观测性

记录但不过度收集：

- request/trace id；
- 模型、adapter、prompt 版本；
- 输入/输出 token 数；
- TTFT、TPOT、总耗时；
- 排队与推理时间；
- finish reason、错误码；
- 安全过滤结果。

敏感文本应脱敏、分级存储并设置保留期。

## 5. 发布

先离线回归，再 shadow/canary，小流量观察成功率、成本和尾延迟，最后逐步放量。保留旧模型与模板的快速回滚路径。

下一步综合实战：[[AI-机器学习从0到1/08-大语言模型训练与应用/21-项目-开源小模型微调与部署|项目-开源小模型微调与部署]]。
