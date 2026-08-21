---
title: BPE、WordPiece 与 SentencePiece
aliases: [BPE WordPiece与SentencePiece]
tags: [AI学习, LLM, Tokenizer, BPE]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# BPE、WordPiece 与 SentencePiece

Tokenizer 决定文本如何变成 token id，影响序列长度、计算成本、多语言表现和输入安全边界。

## 1. BPE 手工示意

语料词频：

```text
low 5, lower 2, newest 6, widest 3
```

从字符开始，统计相邻符号对，反复合并最高频对，例如：

```text
l o -> lo
lo w -> low
e s -> es
es t -> est
```

最后得到可组合的子词词表。推理编码必须严格使用保存的规范化规则、预分词规则、merge 次序和特殊 token。

## 2. 三类方法

| 方法 | 核心选择 | 常见特点 |
|---|---|---|
| BPE | 高频相邻对合并 | 简单、稳定 |
| WordPiece | 依据语言模型似然式准则选合并 | 常见于 BERT 系 |
| SentencePiece | 直接把原始字符串作为输入，支持 BPE/Unigram | 与语言无关、可复现 |

字节级兜底可避免未知字符，但某些文本会变成更多 token。

## 3. 词表大小权衡

词表越大：

- 平均序列可能更短；
- embedding/lm head 参数更多；
- 稀有 token 学习不足；
- 多语言间容量分配更复杂。

Tokenizer 评估应看每种语言/领域的 chars-per-token、未知/字节回退比例、往返可逆性、特殊 token 冲突与边界样例。

## 4. 训练后不可随便更换

模型 embedding 行与 token id 一一对应。更换 tokenizer 会让相同 id 代表不同内容。若扩充少量 token，需扩展 embedding/lm head 并继续训练；不能仅替换词表文件。

## 5. Chat Template

对话模型通常把 system/user/assistant 角色编码为特殊 token 和模板。训练与推理模板必须一致，否则角色边界、终止条件和 loss mask 会错位。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/04-数据Packing与预训练样本|数据Packing与预训练样本]]。
