---
title: SGD、Adam 与学习率调度
aliases: [SGD Adam与学习率调度]
tags: [ai课程/深度学习, ai课程/优化]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# SGD、Adam 与学习率调度

## 标准顺序

```python
optimizer.zero_grad(set_to_none=True)
logits=model(inputs)
loss=loss_fn(logits,targets)
loss.backward()
optimizer.step()
```

梯度默认累积；漏掉清零会把多个 step 相加。官方优化循环也遵循 zero_grad → backward → step。[PyTorch optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

## SGD

```python
optimizer=torch.optim.SGD(
    model.parameters(),lr=0.1,momentum=0.9,weight_decay=1e-4
)
```

SGD 调参更依赖学习率，常获得良好泛化；大 batch 常需配套调整学习率和 warmup。

## AdamW

```python
optimizer=torch.optim.AdamW(
    model.parameters(),lr=3e-4,betas=(0.9,0.999),weight_decay=0.01
)
```

对 bias 与归一化缩放参数是否衰减需显式参数组策略。

## 调度

```python
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
```

确认 `scheduler.step()` 应在每 batch 还是每 epoch。训练日志记录实际 `optimizer.param_groups[i]["lr"]`。

## 梯度裁剪

```python
torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
```

常用于 RNN/Transformer，防止单步爆炸；它不能修复长期错误的数据、loss 或学习率。

## 梯度累积

```python
loss=loss_fn(...)/accum_steps
loss.backward()
if (step+1)%accum_steps==0:
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
```

有效 batch 约为 `micro_batch × accum_steps × data_parallel_world_size`。最后不足累积步数也要处理。

下一课：[[AI-机器学习从0到1/04-深度学习基础/07-参数初始化与梯度稳定性|参数初始化与梯度稳定性]]
