---
title: 卷积 Padding、Stride、Dilation 与输出尺寸
aliases: [卷积Padding Stride Dilation与输出尺寸]
tags: [ai课程/cnn, ai课程/shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/05-CNN完整流程|CNN 完整流程]]。

# 卷积 Padding、Stride、Dilation 与输出尺寸

## 输出公式

对一维空间轴：

$$
O=\left\lfloor\frac{I+2P-D(K-1)-1}{S}+1\right\rfloor
$$

$I$ 输入、$K$ 核、$P$ padding、$S$ stride、$D$ dilation。

有效核大小：

$$
K_{eff}=D(K-1)+1
$$

## 例 1：Same 空间尺寸

`I=28,K=3,P=1,S=1,D=1`：

$$
O=(28+2-2-1)+1=28
$$

```text
[B,1,28,28] → Conv(1→8,k3,p1) → [B,8,28,28]
```

## 例 2：下采样

`I=32,K=3,P=1,S=2`：

$$
O=\lfloor(32+2-2-1)/2+1\rfloor=16
$$

## 例 3：Dilation

`K=3,D=2` 的有效核为 5；它扩大视野而不增加核参数，但采样呈空洞，边界 padding 需相应调整。

## 非对称与偶数核

偶数核或 stride>1 时“same”可能需要左右/上下不同 padding。框架的字符串 padding 行为需结合版本和 stride 检查；最可靠是代公式或打印 Shape。

## 练习

1. `64×64,k5,p2,s1` 输出？
2. `31×31,k3,p0,s2` 输出？
3. `20×20,k3,d3,p3,s1` 输出？

> [!question]- 答案
> 1. 64。2. 15。3. 有效核 7，输出 20。

下一课：[[AI-机器学习从0到1/05-CNN与计算机视觉/04-池化感受野与下采样|池化感受野与下采样]]
