---
title: LeNet 逐层分析
aliases: [LeNet逐层分析]
tags: [ai课程/cnn, ai课程/shape]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/05-CNN完整流程|CNN 完整流程]]。

# LeNet 逐层分析

## 一个适配 28×28 的版本

```python
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,6,5),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(6,16,5),nn.ReLU(),nn.AvgPool2d(2))
        self.classifier=nn.Sequential(
            nn.Flatten(),nn.Linear(16*4*4,120),nn.ReLU(),
            nn.Linear(120,84),nn.ReLU(),nn.Linear(84,10))
    def forward(self,x): return self.classifier(self.features(x))
```

## Shape 与参数

| 层 | 输入 | 输出 | 参数 |
|---|---|---|---:|
| Conv5 1→6 | `[B,1,28,28]` | `[B,6,24,24]` | 156 |
| AvgPool2 | `[B,6,24,24]` | `[B,6,12,12]` | 0 |
| Conv5 6→16 | `[B,6,12,12]` | `[B,16,8,8]` | 2416 |
| AvgPool2 | `[B,16,8,8]` | `[B,16,4,4]` | 0 |
| Flatten | `[B,16,4,4]` | `[B,256]` | 0 |
| Linear 256→120 | `[B,256]` | `[B,120]` | 30,840 |
| Linear 120→84 | `[B,120]` | `[B,84]` | 10,164 |
| Linear 84→10 | `[B,84]` | `[B,10]` | 850 |

总参数 44,426。

## 训练到推理

训练：图片/标签 → 增强与归一化 → logits `[B,10]` → CE → backward。推理：确定性预处理 → logits → Softmax/argmax → 类别名。

> [!warning]
> 输入尺寸改变会改变 Flatten 尺寸并导致 Linear mismatch。可用 dummy forward 计算、AdaptivePool 固定输出，或在设计表中精确追踪。

下一课：[[AI-机器学习从0到1/05-CNN与计算机视觉/07-VGG与深层网络|VGG与深层网络]]
