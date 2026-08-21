---
title: 项目：从零实现并训练 MLP
aliases: [项目-从零实现并训练MLP]
tags: [ai课程/深度学习, ai课程/项目]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# 项目：从零实现并训练 MLP

## 两阶段

1. NumPy 手写 Linear、ReLU、Softmax CE 与 backward。
2. PyTorch 重写并对齐前向、梯度、训练曲线。

## 架构

```text
X [B,20]
Linear 20→64 [B,64]  参数 1344
ReLU [B,64]
Linear 64→32 [B,32]  参数 2080
ReLU [B,32]
Linear 32→3 [B,3]    参数 99
总参数 3523
```

## 数据

用固定 seed 生成三分类高斯簇，先按样本/组切分，再用训练集均值方差标准化。保存数据生成参数。

## PyTorch 骨架

```python
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(20,64),nn.ReLU(),
            nn.Linear(64,32),nn.ReLU(),
            nn.Linear(32,3))
    def forward(self,x): return self.net(x)
```

## 必做实验

- 小 batch 过拟合。
- 学习率 `{1e-4,1e-3,1e-2}`。
- 无/有 weight decay。
- ReLU 与 Tanh。
- 三个 seed 的均值和标准差。

## 验收

- [ ] NumPy 数值梯度检查通过。
- [ ] PyTorch 与 NumPy 同参数前向一致。
- [ ] 标准训练/验证/推理分离。
- [ ] 保存 best/last Checkpoint。
- [ ] 混淆矩阵与每类指标。
- [ ] 重载模型预测一致。
- [ ] README 可复现。

官方 PyTorch 基础路线也按 Tensor、Dataset/DataLoader、模型、Autograd、优化、保存加载组成完整流程。[PyTorch Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro)

下一模块：[[AI-机器学习从0到1/05-CNN与计算机视觉/README|05-CNN与计算机视觉-模块导航]]
