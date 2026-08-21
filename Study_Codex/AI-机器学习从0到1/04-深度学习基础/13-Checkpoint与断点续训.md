---
title: Checkpoint 与断点续训
aliases: [Checkpoint与断点续训]
tags: [ai课程/深度学习, ai课程/pytorch]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# Checkpoint 与断点续训

## 推理权重与训练 Checkpoint

推理通常需要 `model.state_dict()`；精确续训还需要：

```python
checkpoint={
 "model":model.state_dict(),
 "optimizer":optimizer.state_dict(),
 "scheduler":scheduler.state_dict(),
 "scaler":scaler.state_dict() if scaler else None,
 "epoch":epoch,
 "global_step":global_step,
 "best_metric":best_metric,
 "config":config,
 "rng_state":..., 
}
torch.save(checkpoint,path)
```

还应版本化 tokenizer、类别映射、预处理器和数据版本。

## 加载

```python
ckpt=torch.load(path,map_location=device)
model.load_state_dict(ckpt["model"],strict=True)
optimizer.load_state_dict(ckpt["optimizer"])
```

模型结构必须先以兼容配置创建。`strict=False` 会容忍缺失/多余 key，只应在理解差异后使用并检查返回结果。

## Best 与 Last

- `last`：用于中断恢复。
- `best`：验证指标最佳，用于最终评估/部署。

保存最好模型时同时记录对应 epoch 和阈值。恢复训练后 scheduler 的步数和 AMP scaler 也要恢复。

## 原子性与安全

先写临时文件，成功后原子重命名，避免中断产生半文件。不要加载不可信 pickle/Checkpoint；权重格式也可能执行危险反序列化路径，应只使用可信来源和更安全格式选项。

## 可重复续训

即使保存 RNG，数据 worker、分布式采样器和跨硬件算法也可能导致非逐 bit 相同；定义所需复现级别：指标相近、样本顺序相同或严格 bitwise。

下一课：[[AI-机器学习从0到1/04-深度学习基础/14-GPU混合精度与显存|GPU混合精度与显存]]
