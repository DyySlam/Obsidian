---
title: Tensor、计算图与自动微分
aliases: [Tensor计算图与自动微分]
tags: [ai课程/深度学习, ai课程/pytorch]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# Tensor、计算图与自动微分

## Tensor

PyTorch Tensor 同时携带 Shape、dtype、device 和可选梯度历史：

```python
import torch
x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
print(x.shape,x.dtype,x.device,x.requires_grad)
```

## 动态计算图

```python
w=torch.tensor(2.,requires_grad=True)
b=torch.tensor(1.,requires_grad=True)
x=torch.tensor(3.)
y=(w*x+b)**2
y.backward()
print(w.grad,b.grad)  # 42,14
```

前向：$a=wx+b=7,L=a^2=49$。反向：$dL/da=14$，所以 $dL/dw=14x=42$、$dL/db=14$。

PyTorch 在前向执行时构建图，反向用链式法则；图通常每次迭代重建。[Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd)

## Leaf、grad_fn 与累积

- 用户创建且 `requires_grad=True` 的参数常是 leaf。
- 运算结果带 `grad_fn`。
- `.backward()` 将梯度累积到 leaf 的 `.grad`。
- 下一步训练前需 `optimizer.zero_grad()`。

## 停止梯度

```python
with torch.no_grad():
    prediction=model(x)

detached=x.detach()
```

`no_grad` 用于推理/更新，`detach` 返回与当前图断开的视图。错误 detach 会让参数没有梯度。

## 向量输出

反向需要标量，或显式提供上游梯度：

```python
y=x**2              # [2,2]
y.sum().backward()  # 标量
```

## Shape 不变量

参数与其 `.grad` Shape 相同。检查 `None`、NaN、Inf 和范数：

```python
for name,p in model.named_parameters():
    if p.grad is not None:
        print(name,p.shape,p.grad.shape,p.grad.norm())
```

> [!warning]
> `.item()`、转 NumPy、`detach` 或在无梯度区使用中间值都可能切断图；原地修改也可能破坏反向保存值。

下一课：[[AI-机器学习从0到1/04-深度学习基础/02-神经元激活函数与MLP|神经元激活函数与MLP]]
