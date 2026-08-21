---
title: 混合精度、梯度累积与 Checkpoint
aliases: [混合精度梯度累积与Checkpoint]
tags: [AI学习, LLM, 混合精度, Checkpoint]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# 混合精度、梯度累积与 Checkpoint

## 1. FP16、BF16 与 FP32

- FP32：范围和精度高，内存与带宽成本大。
- FP16：精度较高但指数范围小，训练常需 loss scaling。
- BF16：指数范围接近 FP32、尾数更短，支持硬件上常更易稳定。

典型策略：矩阵计算用 BF16/FP16，部分归一化、累加、优化器状态保留 FP32。

## 2. 梯度累积

单设备 micro-batch 为 $b$，累积 $a$ 次，数据并行设备 $n$：

$$B_{\text{global}}=b\times a\times n$$

若每个 micro-batch 的 loss 是均值，反向前通常除以 $a$：

```python
optimizer.zero_grad(set_to_none=True)
for micro in range(accum_steps):
    with autocast:
        loss = model(batch[micro]).loss / accum_steps
    loss.backward()
clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

若最后一个累积窗口样本数不同，应按有效 token 数加权，而不是机械除以固定次数。

## 3. Activation Checkpointing

前向不保存某些中间激活，反向时重算，以计算换显存。它不同于“训练断点 checkpoint”。

## 4. 可恢复的训练断点

至少保存：

- model 参数；
- optimizer 状态；
- lr scheduler；
- gradient scaler；
- global step、已见 token 数；
- Python/NumPy/PyTorch/CUDA RNG；
- sampler/dataloader 位置；
- 模型、数据、代码配置和版本。

只保存权重只能“加载模型”，不能保证无缝续训。

## 5. 恢复测试

在小实验中训练 N 步保存，再恢复训练 1 步；与不中断的第 N+1 步比较 batch、loss、参数更新。分布式规模变化时可能无法逐位复现，应明确“语义恢复”与“逐位恢复”的目标。

下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/07-LLM分布式训练|LLM分布式训练]]。
