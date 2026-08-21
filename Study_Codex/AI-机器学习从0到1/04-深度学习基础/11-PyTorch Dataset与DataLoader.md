---
title: PyTorch Dataset 与 DataLoader
aliases: [PyTorch Dataset与DataLoader]
tags: [ai课程/深度学习, ai课程/pytorch]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

# PyTorch Dataset 与 DataLoader

## Dataset

Map-style Dataset 实现长度与按索引取样：

```python
from torch.utils.data import Dataset
class TabularDataset(Dataset):
    def __init__(self,X,y): self.X=X; self.y=y
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.X[i],self.y[i]
```

单样本 `x [D]`、label 标量；DataLoader 默认 collate 后 batch 为 `[B,D]`、`[B]`。

## DataLoader

```python
loader=DataLoader(
    dataset,batch_size=64,shuffle=True,num_workers=4,
    pin_memory=True,drop_last=False,
)
```

- train 通常 shuffle；val/test 不需。
- `drop_last=True` 丢弃最后小 batch，可能丢数据。
- `num_workers` 需基准测试，不是越大越好。
- CUDA 下 `pin_memory` 可帮助异步传输。

PyTorch 数据加载核心类是 `DataLoader`，并区分 map-style 与 iterable-style Dataset。[官方 data 文档](https://docs.pytorch.org/docs/stable/data.html)

## 变长序列 collate

样本 token 长度不同，需要 padding 与 mask：

```text
raw sequences lengths [5,3,4]
tokens [B,T_max]=[3,5]
attention_mask [3,5]
```

自定义 `collate_fn` 负责动态 padding，padding label 使用 ignore_index。

## 随机性

多 worker 的随机增强需要正确播种；官方文档建议用 worker seed 和 Generator 控制。记录 sampler、shuffle、drop_last 和 seed。

## 性能

用 profiler 区分：磁盘读取、解码、增强、collate、Host→Device、GPU 计算。预取过多也会占用内存。

下一课：[[AI-机器学习从0到1/04-深度学习基础/12-标准训练验证与推理循环|标准训练验证与推理循环]]
