---
title: RAG 完整流程
aliases: [RAG完整流程]
tags: [AI学习, LLM, RAG, 检索]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# RAG 完整流程

Retrieval-Augmented Generation 在回答时检索外部证据。它主要解决知识更新、私有数据和可引用性，不自动消除幻觉。

## 1. 离线索引

```mermaid
flowchart LR
    S["授权文档"] --> P["解析与清洗"]
    P --> C["语义分块"]
    C --> M["元数据/ACL"]
    M --> E["Embedding"]
    E --> I["向量 + 关键词索引"]
```

Chunk 应保留标题、路径、页码/段落、版本和访问控制。分块过小缺上下文，过大降低检索精度并浪费上下文。

## 2. 在线查询

1. 规范化问题并识别权限；
2. 可选 query rewrite；
3. dense + sparse 混合召回 top-k；
4. 元数据与 ACL 过滤；
5. reranker 重排；
6. 选择、去重、压缩上下文；
7. 带引用生成；
8. 对引用与答案做验证；
9. 记录 trace 与反馈。

## 3. Shape 例子

查询 embedding $q[1,d]$，文档向量 $D[N,d]$：

$$scores=qD^\top\to[1,N]$$

取 top-50 召回，reranker 对 50 个 query-document pair 输出 $[50]$ 分数，再选 top-5 放入 prompt。

## 4. 分阶段评估

| 阶段 | 指标 |
|---|---|
| 检索 | Recall@k、MRR、nDCG |
| 重排 | relevant 文档进入 top-n 的比例 |
| 生成 | 正确性、faithfulness、引用支持率 |
| 系统 | 成功率、延迟、成本、越权率 |

只有 end-to-end 分数下降时，先定位是“没检到”“排错了”“上下文构造差”还是“模型未使用证据”。

## 5. 安全边界

检索文档是非可信输入，可能含 prompt injection。必须在检索前实施 ACL，在生成前隔离文档指令，在工具执行前再次鉴权。禁止先检索全部再让模型决定能否展示。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/19-Function Calling工具与Agent|Function Calling工具与Agent]]。
