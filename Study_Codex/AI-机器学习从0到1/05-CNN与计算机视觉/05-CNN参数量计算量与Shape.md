---
title: CNN 参数量、计算量与 Shape
aliases: [CNN参数量计算量与Shape]
tags: [ai课程/cnn, ai课程/shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/05-CNN完整流程|CNN 完整流程]]。

# CNN 参数量、计算量与 Shape

## 普通卷积

参数：

$$
C_{out}(C_{in}K_hK_w+1)
$$

每个输出位置 MACs 约 $C_{in}K_hK_w$，总 MACs：

$$
B H_{out}W_{out}C_{out}C_{in}K_hK_w
$$

是否把一次乘加计为 1 MAC 或 2 FLOPs 必须明确。

## 例子

输入 `[1,64,56,56]`，`Conv 64→128,k3,p1`：

```text
output [1,128,56,56]
params 128×(64×3×3+1)=73,856
MACs 56×56×128×64×9 ≈231M（不含 batch）
```

参数不随 H/W 变，计算和激活显存随 H/W 变。

## 1×1 卷积

只混合通道：`[B,Cin,H,W]→[B,Cout,H,W]`，参数 $C_{in}C_{out}+C_{out}$。用于通道投影、瓶颈和 shortcut。

## Depthwise separable

Depthwise：每输入通道一个 K×K 核；Pointwise：1×1 混合通道。

参数约：

$$
C_{in}K^2+C_{in}C_{out}
$$

远小于普通 $C_{in}C_{out}K^2$，但真实速度取决于硬件与 kernel。

## Shape 表模板

| 层 | 输入 | 配置 | 输出 | 参数 |
|---|---|---|---|---:|
| Conv | `[B,C,H,W]` | | | |

任何 CNN 设计先填写此表，再写代码。

下一课：[[AI-机器学习从0到1/05-CNN与计算机视觉/06-LeNet逐层分析|LeNet逐层分析]]
