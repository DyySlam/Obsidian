---
title: ResNet 与残差块 Shape 对齐
aliases: [ResNet与残差块Shape对齐]
tags: [ai课程/cnn, ai课程/shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/05-CNN完整流程|CNN 完整流程]]。

# ResNet 与残差块 Shape 对齐

## BasicBlock

```text
x [B,C,H,W]
Conv3 C→C,s1 → BN → ReLU [B,C,H,W]
Conv3 C→C,s1 → BN        [B,C,H,W]
+ identity x             [B,C,H,W]
ReLU                     [B,C,H,W]
```

公式 $y=ReLU(F(x)+x)$。

## 下采样块

输入 `[B,64,56,56]`，输出通道 128、stride 2：

```text
main: Conv3 64→128,s2  [B,128,28,28]
      Conv3 128→128    [B,128,28,28]
skip: Conv1 64→128,s2  [B,128,28,28]
add                    [B,128,28,28]
```

shortcut 既对齐通道又对齐空间。

## Bottleneck

```text
x [B,256,H,W]
1×1 256→64      [B,64,H,W]
3×3 64→64       [B,64,H,W]
1×1 64→256      [B,256,H,W]
+ x             [B,256,H,W]
```

先降维后做昂贵 3×3，再升维；expansion 常为 4。

## ResNet-风格整体

```text
input [B,3,224,224]
stem conv7 s2         [B,64,112,112]
maxpool s2            [B,64,56,56]
stage1                [B,256,56,56]
stage2                [B,512,28,28]
stage3                [B,1024,14,14]
stage4                [B,2048,7,7]
global avg pool       [B,2048]
linear                [B,C]
```

具体通道取决于 BasicBlock/Bottleneck 型号。

## 常见错误

- stride 只在一条支路使用。
- add 前 H/W 或 C 不同。
- 使用 concat 代替 add，改变通道。
- BN/ReLU 顺序与预训练结构不匹配。

下一课：[[AI-机器学习从0到1/05-CNN与计算机视觉/09-图像数据增强与归一化|图像数据增强与归一化]]
