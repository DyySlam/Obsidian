---
title: GPU 显存估算速查表
aliases: [GPU显存估算速查表]
tags: [AI学习, 附录, GPU, 显存, 速查]
status: reference
created: 2026-08-12
---

# GPU 显存估算速查表

## 1. 基础字节

| dtype | bytes/element |
|---|---:|
| FP32 | 4 |
| FP16/BF16 | 2 |
| INT8 | 1 |
| INT4 | 0.5 理论值，实际有 scale/元数据 |

权重推理粗估：

$$M_{\text{weights}}\approx N_{\text{params}}\times bytes$$

7B 参数 BF16 理论约 14 GB，但运行时还需缓存、临时张量和 allocator 余量。

## 2. 训练

$$M\approx weights+gradients+optimizer+activations+temporary$$

Adam 混合精度可能包含低精度权重、FP32 master weights、FP32 梯度/状态；不能只用“参数×2 bytes”估训练显存。ZeRO/FSDP 会分片部分状态。

## 3. 激活

激活与 batch、序列/分辨率、层数和隐藏维相关。Transformer Attention 的朴素矩阵随 $T^2$；高效内核改变中间存储但不改变语义。

## 4. KV Cache

$$M_{KV}=2LBh_{kv}Td_h\times bytes$$

示例：32 层、8 KV 头、$d_h=128$、4096 token、BF16、batch 1，约 512 MiB。并发 32 条若长度都满，粗略乘 32。

## 5. 实测流程

1. 静态粗估；
2. 小 batch dry run；
3. 记录峰值 allocated/reserved；
4. 覆盖最长真实输入；
5. 留出 10%～20% 及运行时余量；
6. 压测并发、取消和碎片。

OOM 对策顺序：减 batch/长度 → 混合精度 → checkpointing → 高效 attention → 梯度累积 → 分片/并行 → 模型压缩。
