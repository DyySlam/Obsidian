---
title: 项目：从零训练 MiniGPT
aliases: [项目-从零训练MiniGPT]
tags: [AI学习, Transformer, GPT, 项目, PyTorch]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/07-序列模型与Transformer/00-Transformer完整流程-从文本到训练与推理|Transformer 完整流程]]。

# 项目：从零训练 MiniGPT

目标：在小型文本上亲手实现 Decoder-only Transformer，打通数据、模型、训练、生成、评估和保存。这里追求结构正确与可解释，不追求大模型能力。

## 1. 推荐配置

| 项 | 值 |
|---|---:|
| 字符或小型 BPE 词表 $V$ | 100～8000 |
| 上下文长度 $T$ | 128 |
| 层数 $L$ | 4 |
| 隐藏维 $d$ | 256 |
| 头数 $h$ | 4 |
| FFN 维度 | 1024 |
| batch | 16～64 |

## 2. 数据样本

把连续 token 流切成长度 $T+1$ 的窗口：

```python
chunk = tokens[start:start + T + 1]
x = chunk[:-1]   # [T]
y = chunk[1:]    # [T]
```

批处理后 $x,y=[B,T]$。划分 train/val 前先按文档或时间切分，避免相邻窗口跨集合泄漏。

## 3. 模型 Shape

```text
ids                    [B,T]
token embedding        [B,T,d]
+ position / RoPE      [B,T,d]
L × DecoderBlock       [B,T,d]
final norm             [B,T,d]
lm_head                [B,T,V]
cross entropy          scalar
```

## 4. 最小训练骨架

```python
model.train()
for step, (x, y) in enumerate(loader):
    x, y = x.to(device), y.to(device)
    logits = model(x)                  # [B,T,V]
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1)
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

真实训练再加入混合精度、warmup + cosine 学习率、梯度累积、验证、checkpoint 和随机种子。

## 5. 生成循环

```python
@torch.no_grad()
def generate(model, ids, max_new_tokens, temperature=0.8):
    model.eval()
    for _ in range(max_new_tokens):
        ctx = ids[:, -model.max_seq_len:]
        logits = model(ctx)[:, -1, :] / temperature
        probs = logits.softmax(dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, nxt], dim=1)
    return ids
```

进阶版加入 top-k/top-p、EOS、重复惩罚和 KV Cache。

## 6. 验收测试

- [ ] Q/K/V、注意力矩阵、logits shape 与设计一致
- [ ] causal 防泄漏单元测试通过
- [ ] 在一个小 batch 上可过拟合
- [ ] train loss 与 val loss 均记录
- [ ] 保存 model、optimizer、scheduler、step 与配置
- [ ] 加载 checkpoint 后相同输入 logits 一致
- [ ] 生成能停止，并可控制随机种子
- [ ] README 写明数据许可、硬件、耗时和局限

## 7. 实验记录

| 实验 | 改动 | train loss | val loss | 生成观察 |
|---|---|---:|---:|---|
| baseline | 4L/4H/256d |  |  |  |
| no position | 移除位置 |  |  |  |
| context 64 | 缩短上下文 |  |  |  |

完成后进入 [[AI-机器学习从0到1/08-大语言模型训练与应用/01-LLM生命周期总览|LLM生命周期总览]]，把“小型结构训练”扩展为现代 LLM 工程。
