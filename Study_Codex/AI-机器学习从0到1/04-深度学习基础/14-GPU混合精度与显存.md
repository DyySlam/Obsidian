---
title: GPU、混合精度与显存
aliases: [GPU混合精度与显存]
tags: [ai课程/深度学习, ai课程/gpu]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# GPU、混合精度与显存

## Device

模型与输入需在同一设备：

```python
device=("cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu")
model.to(device); X=X.to(device)
```

频繁 CPU/GPU 往返会同步并拖慢训练。

## 显存组成

训练显存近似包括：

- 参数。
- 梯度。
- 优化器状态（Adam 两个矩）。
- 激活与反向保存值。
- 临时 kernel workspace、通信 buffer、碎片。

激活常随 `batch × sequence/resolution × layers × hidden` 增长；OOM 不只由参数量决定。

## 混合精度

```python
with torch.autocast(device_type="cuda",dtype=torch.float16):
    logits=model(X); loss=loss_fn(logits,y)
scaler.scale(loss).backward()
scaler.step(optimizer); scaler.update()
```

FP16 范围窄，GradScaler 防止小梯度下溢；BF16 范围接近 FP32，通常不需要 loss scaling，但硬件需支持。

## 降显存

- 减小 micro-batch，梯度累积。
- 减序列长度/分辨率。
- activation checkpointing：以重算换内存。
- 冻结参数、PEFT。
- 低精度参数/优化器。
- 分片优化器、梯度和参数。

## 测量

先 profile 峰值和时间，不只看任务管理器。异步 GPU 计时需同步或使用 CUDA events。

> [!warning]
> `torch.cuda.empty_cache()` 不会释放仍被 Tensor 引用的内存，也不是修复泄漏的通用方案。找出还活着的计算图或大 Tensor。

下一课：[[AI-机器学习从0到1/04-深度学习基础/15-深度学习训练故障诊断|深度学习训练故障诊断]]
