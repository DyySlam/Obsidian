---
tags:
  - 深度学习
  - PyTorch
  - 基础
  - 工具
created: 2026-07-22
aliases:
  - PyTorch教程
  - Tensor
  - autograd
  - nn.Module
  - train模式
  - eval模式
updated: 2026-11-04
---

# PyTorch 基础

> [!abstract] 概述
> PyTorch 是由 Meta（原 Facebook）AI 研究团队开发的开源深度学习框架，以**动态计算图**、**Pythonic 的 API** 和**强大的自动求导机制**著称。它既是研究界的首选工具，也广泛应用于工业落地。
>
> 本笔记是运镜小车深度学习项目的基石篇。在小车的世界里：
> - **Tensor** = 小车各类传感器（IMU、编码器、相机）输出的数据格式，是一切计算的"通用货币"；
> - **autograd** = 小车的自动故障追溯系统，能沿着数据流向自动回溯每个环节的影响；
> - **nn.Module** = 小车的模块化设计，每个传感器/控制器都是一个可独立替换、可组合的模块；
> - **训练循环** = 小车的调试流程（采集数据 → 分析误差 → 调整参数 → 验证效果）。
>
> 掌握这些核心概念后，建议进入 [[MLP-DNN完整流程详解]] 把完整流程跑通，再深入 [[CNN完整流程详解]]、[[反向传播详解]]、[[优化器对比]]。

---

## 1. Tensor 基础

Tensor（张量）是 PyTorch 的核心数据结构，类似于 NumPy 的 ndarray，但可以在 GPU 上加速运算。
### 1.1 创建 Tensor

```python
import torch
import numpy as np

# 1. 从 Python 列表创建
x = torch.tensor([[1, 2], [3, 4]])
# tensor([[1, 2],
#         [3, 4]])

# 2. 从 NumPy 创建（共享内存）
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)

# 3. 常用工厂方法
torch.zeros(3, 4)          # 全 0
torch.ones(3, 4)           # 全 1
torch.rand(3, 4)           # 均匀分布 [0, 1)
torch.randn(3, 4)          # 标准正态分布
torch.arange(0, 10, 2)     # tensor([0, 2, 4, 6, 8])
torch.linspace(0, 1, 5)    # tensor([0.0, 0.25, 0.5, 0.75, 1.0])
torch.eye(3)               # 单位矩阵
torch.full((2, 3), 7.0)    # 全 7
torch.empty(2, 3)          # 未初始化（值是内存残留，慎用）
```

> [!tip] 工厂方法的 dtype 推断
> `torch.tensor(...)` 会根据输入推断 dtype（整数 → int64，浮点 → float32）。而 `torch.zeros/ones/rand` 默认 float32。深度学习中**模型参数几乎都是 float32**，建议显式指定以避免踩坑。

### 1.2 Tensor 的形状、dtype、device

每个 Tensor 有三个关键属性：

| 属性 | 含义 | 小车类比 |
|------|------|----------|
| `shape` | 形状（各维度大小） | 数据有几个通道、多少采样点 |
| `dtype` | 数据类型 | 传感器精度（高精度 float32 / 低精度 int8） |
| `device` | 所在设备（CPU/GPU） | 数据在边缘端还是云端处理 |

```python
x = torch.randn(2, 3, 4)

print(x.shape)      # torch.Size([2, 3, 4])
print(x.size())     # 等价于 shape
print(x.dtype)      # torch.float32
print(x.device)     # cpu

# 修改属性
y = x.to(torch.float64)       # 转换 dtype
z = x.to('cuda')              # 移到 GPU
w = x.int()                   # 快捷转换（等价 .to(torch.int32)）
```

> [!warning] dtype 不匹配是常见报错源
> 两个 Tensor 运算时 dtype 必须一致，否则报 `RuntimeError`。尤其是从 NumPy 来的数据（float64）与模型参数（float32）混用时。

### 1.3 Tensor 与 NumPy 互转

```python
# Tensor -> NumPy（共享内存，修改一方会影响另一方）
t = torch.ones(5)
arr = t.numpy()

# NumPy -> Tensor（共享内存）
arr = np.ones(5)
t = torch.from_numpy(arr)

# 不共享内存的拷贝版本
t = torch.tensor(arr)        # 深拷贝
t = torch.from_numpy(arr.copy())
```

> [!note] CUDA 上的 Tensor 不能直接 `.numpy()`
> 必须先 `.cpu()` 再 `.numpy()`：`t.cuda().cpu().numpy()`。因为 NumPy 只支持 CPU。

---

## 2. Tensor 操作（形状变换与索引）

### 2.1 形状变换

```python
x = torch.arange(12)          # shape: [12]

# reshape / view：改变形状（元素总数不变）
x.reshape(3, 4)               # [3, 4]
x.view(3, 4)                  # 同上，但要求内存连续
x.reshape(2, -1)             # -1 自动推断 -> [2, 6]

# permute：交换维度顺序（转置的高维版）
img = torch.randn(3, 224, 224)        # [C, H, W]
img.permute(1, 2, 0)                  # [H, W, C]

# transpose：交换两个指定维度
x = torch.randn(2, 3)
x.transpose(0, 1)                     # [3, 2]
x.T                                   # 二维转置的快捷写法

# squeeze / unsqueeze：去除/增加长度为 1 的维度
x = torch.randn(1, 3, 1, 4)
x.squeeze()                           # [3, 4]   去掉所有 1 维
x.squeeze(0)                          # [3, 1, 4] 去掉指定位置的 1 维
x.unsqueeze(0)                        # [1, 1, 3, 1, 4] 在指定位置插入 1 维

# expand / repeat：扩展维度
x = torch.randn(1, 3)
x.expand(4, 3)                        # [4, 3] 广播式扩展（不复制内存）
x.repeat(4, 1)                        # [4, 3] 实际复制数据
```

> [!tip] view vs reshape
> - `view` 要求 Tensor **内存连续**（contiguous），否则报错；速度略快。
> - `reshape` 自动处理不连续情况，必要时会拷贝；更安全。
> 经过 `permute/transpose` 后的 Tensor 通常不连续，此时用 `reshape` 或先 `.contiguous()` 再 `view`。

> [!example] 运镜小车场景：图像数据维度变换
> 相机输出 `[H, W, C]`，但 PyTorch 卷积层需要 `[C, H, W]`：
> ```python
> frame = torch.randn(480, 640, 3)      # 相机原始帧
> frame = frame.permute(2, 0, 1)        # [3, 480, 640] 供 Conv2d 使用
> batch = frame.unsqueeze(0)            # [1, 3, 480, 640] 加 batch 维
> ```

### 2.2 索引与切片

```python
x = torch.arange(12).reshape(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

# 基础索引（与 NumPy 一致）
x[0]                # 第 0 行 -> [0,1,2,3]
x[1, 2]             # 第 1 行第 2 列 -> 6
x[:, 1]             # 所有行的第 1 列 -> [1,5,9]
x[0:2]              # 第 0~1 行
x[:, ::2]           # 所有行，步长 2 取列

# 布尔索引（掩码）
mask = x > 5
x[mask]             # 一维 Tensor: [6,7,8,9,10,11]
x[x > 5] = 0        # 就地置零

# 花式索引
idx = torch.tensor([0, 2])
x[idx]              # 取第 0、2 行

# torch.index_select / torch.gather（更灵活）
torch.index_select(x, 0, torch.tensor([0, 2]))
```

> [!warning] 索引产生的是视图（view）而非拷贝
> `y = x[0]` 后修改 `y` 会影响 `x`。需要独立副本时用 `y = x[0].clone()`。

---

## 3. Tensor 运算

### 3.1 逐元素运算

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

a + b            # [5, 7, 9]
a * b            # [4, 10, 18]   逐元素相乘（不是矩阵乘！）
a / b
a ** 2
torch.exp(a)
torch.log(a)
torch.sqrt(a)

# 运算符与函数等价
a.add(b)         # 等价 a + b
a.mul(b)         # 等价 a * b

# 带下划线的就地操作（in-place，节省内存但会破坏 autograd 历史）
a.add_(b)        # a 被原地修改
```

> [!warning] 就地操作（in-place）与 autograd 冲突
> 对 `requires_grad=True` 的 Tensor 用 in-place 操作可能导致 `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`。训练中尽量少用 `_` 后缀操作。

### 3.2 矩阵乘法

```python
A = torch.randn(2, 3)
B = torch.randn(3, 4)

# 三种等价的二维矩阵乘法
C = A @ B                # 推荐，Python 3.5+
C = torch.matmul(A, B)
C = A.mm(B)              # 仅限 2D

# 批量矩阵乘法（高维）
A = torch.randn(10, 2, 3)    # batch=10
B = torch.randn(10, 3, 4)
C = torch.bmm(A, B)          # [10, 2, 4]
C = A @ B                    # matmul 也支持批量

# 逐元素乘法（注意区分！）
A = torch.randn(2, 3)
B = torch.randn(2, 3)
A * B              # 逐元素
A.mul(B)           # 逐元素
```

> [!danger] `*` 与 `@` 是新手最常混淆的运算符
> - `*`（`mul`）：逐元素相乘，要求形状一致（或可广播）。
> - `@`（`matmul`/`mm`）：矩阵乘法，要求 `A.shape[-1] == B.shape[-2]`。
> 在 `nn.Linear` 内部使用的是矩阵乘法，全连接层 `y = x @ W^T + b`。

### 3.3 广播机制 Broadcasting

广播规则与 NumPy 完全一致：从右向左对齐维度，维度为 1 或缺失的会被扩展。

```python
A = torch.randn(3, 4)
B = torch.randn(4)        # [4] 视作 [1, 4] -> 广播成 [3, 4]
A + B                     # [3, 4] OK

A = torch.randn(3, 1, 5)
B = torch.randn(1, 4, 5)
A + B                     # [3, 4, 5] OK

# 常见用法：给每个样本加偏置
x = torch.randn(10, 5)    # 10 个样本，5 维特征
bias = torch.randn(5)     # 5 维偏置
x + bias                  # 自动广播 -> [10, 5]
```

> [!example] 广播可视化
> ```
> A: (3, 4)        B: (4,)      对齐: (3, 4)
>                                 (1, 4) 广播扩展
> 结果: (3, 4)
> ```
> 记忆口诀：**从右往左对齐，1 可扩，缺省当 1**。

---

## 4. 自动求导 autograd

> [!abstract] autograd 的本质
> autograd 是 PyTorch 的**自动微分引擎**。类比运镜小车的**自动故障追溯系统**：当小车最终轨迹出现偏差时，系统能沿着数据的流向，自动回溯计算出"每个传感器/每个控制环节对这个偏差贡献了多少"——这就是梯度。

autograd 通过记录 Tensor 上的所有操作构建一个**有向无环图（DAG，计算图）**，调用 `.backward()` 时沿图反向传播，自动算出每个 `requires_grad=True` 的 Tensor 的梯度。

### 4.1 requires_grad 与 backward

```python
import torch

# 标记需要求导
x = torch.tensor([2.0, 3.0], requires_grad=True)

# 前向计算（autograd 自动记录这些操作）
y = x ** 2          # y = [4, 9]
z = y.sum()         # z = 13

# 反向传播
z.backward()

# 查看梯度：dz/dx = 2x = [4, 6]
print(x.grad)       # tensor([4., 6.])
```

```mermaid
graph LR
    X["x (leaf)<br/>requires_grad=True"] -->|"x**2"| Y["y = x²"]
    Y -->|"sum"| Z["z = Σy<br/>scalar"]
    Z -->|"backward()"| Y
    Y -->|"chain rule"| X
    X -->|"x.grad = 2x"| GRAD["梯度: [4, 6]"]

    style X fill:#fde68a
    style Z fill:#bbf7d0
    style GRAD fill:#fecaca
```

### 4.2 计算图与叶子节点

- **叶子节点（leaf）**：用户直接创建的、`requires_grad=True` 的 Tensor，`is_leaf=True`。
- **中间结果**：由操作产生的 Tensor，非叶子。
- `.grad` 默认只累积在**叶子节点**上。要看中间梯度需用 `retain_grad()` 或 hooks。

```python
x = torch.tensor(2.0, requires_grad=True)   # 叶子
y = x * 2                                    # 中间
z = y ** 2                                   # 输出
z.backward()
print(x.grad)        # dz/dx = 4x = 8.0
# y.grad 为 None（非叶子，且未 retain）
```

### 4.3 梯度累加与 zero_grad

> [!danger] 梯度是累加（accumulate）而非覆盖
> PyTorch 的 `.grad` 在每次 `backward()` 后会**累加**到已有值上，而不是覆盖。这是为了支持小批量梯度累加（gradient accumulation）等场景，但**忘记清零会导致梯度错误**。

```python
w = torch.tensor(1.0, requires_grad=True)

for i in range(3):
    y = (w * 2).sum()
    y.backward()
    print(w.grad)   # 2, 4, 6  ——  累加了！

# 正确做法：每次 backward 前清零
optimizer = torch.optim.SGD([w], lr=0.1)
for i in range(3):
    optimizer.zero_grad()          # 关键！清零梯度
    y = (w * 2).sum()
    y.backward()
    optimizer.step()
```

> [!tip] 梯度累加的正面用途
> 显存不够时，可以多次小 batch 前向+反向累加梯度，再统一 `step()`，等效于更大 batch：
> ```python
> optimizer.zero_grad()
> for i, (x, y) in enumerate(loader):
>     loss = compute_loss(model, x, y) / accum_steps
>     loss.backward()
>     if (i + 1) % accum_steps == 0:
>         optimizer.step()
>         optimizer.zero_grad()
> ```

### 4.4 detach() 与 no_grad()

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2

# detach()：从计算图剥离，得到一个不求导的新 Tensor
y_det = y.detach()        # 仍是 4.0，但 requires_grad=False
# 修改 y_det 不会影响反向传播

# torch.no_grad()：上下文管理器，内部所有操作不建图
with torch.no_grad():
    z = x * 3             # z.requires_grad == False

# 推理时务必用 no_grad，省内存省时间
model.eval()
with torch.no_grad():
    output = model(input)
```

> [!warning] 何时用 detach / no_grad
> | 场景 | 工具 | 原因 |
> |------|------|------|
> | 推理（eval） | `with torch.no_grad():` | 不需要梯度，省内存 |
> | 把中间值当数据用（如记录、喂给目标网络） | `.detach()` | 切断梯度流 |
> | 更新非梯度参数（如 EMA） | `no_grad` + 原地操作 | 避免污染计算图 |

### 4.5 计算图的生命周期

```mermaid
graph TD
    A["创建 requires_grad=True 的 Tensor"] --> B["前向传播：自动记录操作，构建 DAG"]
    B --> C["得到标量输出 loss"]
    C --> D["调用 loss.backward()"]
    D --> E["反向遍历图，计算梯度<br/>存入 .grad"]
    E --> F["计算图被释放（默认）<br/>中间张量的 grad_fn 消失"]
    F --> G["optimizer.step() 用梯度更新参数"]
    G --> B

    style A fill:#fde68a
    style D fill:#bbf7d0
    style F fill:#fecaca
```

> [!note] 计算图是一次性的
> 默认 `backward()` 后计算图会被释放（`retain_graph=False`）。所以**同一个 loss 不能 backward 两次**，除非 `loss.backward(retain_graph=True)`。每个训练迭代都会新建一张图。

---

## 5. nn.Module 基础

> [!abstract] nn.Module 的设计哲学
> `nn.Module` 是所有神经网络组件的基类。类比运镜小车的**模块化设计**：每个传感器、每个控制器都是一个 Module，可以独立装配、可以嵌套组合。底盘是一个 Module，里面装着电机控制器（子 Module）、编码器读取模块（子 Module），层层嵌套。

### 5.1 `__init__` + `forward` 模式

自定义网络只需两步：在 `__init__` 中声明组件，在 `forward` 中定义数据流。

```python
import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self, in_features, hidden, num_classes):
        super().__init__()                       # 必须调用父类初始化
        self.fc1 = nn.Linear(in_features, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = SimpleNet(10, 32, 3)
print(model)
# SimpleNet(
#   (fc1): Linear(in_features=10, out_features=32, bias=True)
#   (relu): ReLU()
#   (fc2): Linear(in_features=32, out_features=3, bias=True)
)
```

> [!tip] forward 调用的等价写法
> `model(x)` 实际上调用的是 `model.__call__(x)`，后者会先执行 hooks，再调用 `forward(x)`。**永远用 `model(x)` 而非 `model.forward(x)`**，否则 hooks（如 hook、debug、profiling）不生效。

### 5.2 parameters() 与子模块注册

```python
model = SimpleNet(10, 32, 3)

# 遍历所有可学习参数
for name, param in model.named_parameters():
    print(name, param.shape)
# fc1.weight torch.Size([32, 10])
# fc1.bias   torch.Size([32])
# fc2.weight torch.Size([3, 32])
# fc2.bias   torch.Size([3])

# 仅取参数张量
list(model.parameters())

# buffers（非参数但需保存的状态，如 BN 的 running_mean）
list(model.buffers())

# 访问子模块（两种方式等价）
model.fc1
model['fc1']               # 也支持

# 子模块自动注册的条件：赋值给 self.xxx 且是 nn.Module
# 动态注册可用 add_module(name, module)
```

> [!note] nn.ModuleList vs nn.Sequential vs Python list
> | 容器 | 自动注册为子模块 | 顺序执行 | 适用场景 |
> |------|:---:|:---:|------|
> | `nn.Sequential` | 是 | 是 | 线性堆叠 |
> | `nn.ModuleList` | 是 | 否（需手动循环） | 不定层数、需灵活控制 |
> | `nn.ModuleDict` | 是 | 否 | 按名字索引 |
> | 普通 Python `list` | **否**（参数不会被识别！） | — | 错误用法，参数无法保存/优化 |

```python
# 错误示范：参数不会被注册！
self.layers = [nn.Linear(10, 10) for _ in range(5)]   # list

# 正确写法
self.layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(5)])
# forward 中：
for layer in self.layers:
    x = layer(x)
```

### 5.3 model.to(device) 与训练/评估模式

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = SimpleNet(10, 32, 3)
model.to(device)          # 模型参数移到 GPU

# 数据也要移到同一设备
x = x.to(device)
y = model(x)

# 训练 / 评估模式切换（影响 Dropout、BatchNorm 行为）
model.train()             # 训练模式（默认）
model.eval()              # 评估模式：关闭 Dropout，BN 用全局统计量
```

> [!warning] train() / eval() 必须显式切换
> 忘记 `model.eval()` 会导致：评估时 Dropout 仍在随机丢弃、BatchNorm 用 batch 统计量导致结果不稳定。验证完记得切回 `model.train()`。详细机制见 5.4 节。

### 5.4 model.train() 与 model.eval() 详解

> [!abstract] 它们只是切换一个布尔开关，不是"训练 vs 推理"的算法语义
> `model.train()` / `model.eval()` 把模块的 `training` 属性设为 `True` / `False`，并**递归**传给所有子模块。真正改变行为的是各个层自己：Dropout 看这个开关决定是否随机丢弃，BatchNorm 看它决定用哪套统计量。**如果你的自定义层不检查 `self.training`，切换对它没有任何影响。**

#### 5.4.1 开关到底影响了谁

```mermaid
flowchart TD
    A["model.train()"] --> B["self.training = True<br/>递归传播到所有子模块"]
    B --> C["Dropout: 随机置零 + 按 1/(1-p) 缩放"]
    B --> D["BatchNorm: 用当前 batch 统计量<br/>并更新 running_mean / running_var"]
    B --> E["DropPath / Stochastic Depth: 随机跳过残差分支"]

    F["model.eval()"] --> G["self.training = False<br/>递归传播到所有子模块"]
    G --> H["Dropout: 原样直通（不置零）"]
    G --> I["BatchNorm: 用 running 统计量<br/>且不更新"]
    G --> J["DropPath: 全部保留"]

    style B fill:#fde68a
    style G fill:#bbf7d0
```

| 模块 | `model.train()` 时 | `model.eval()` 时 |
|------|--------------------|-------------------|
| `nn.Dropout` / `Dropout2d` / `Dropout3d` | 按概率 $p$ 随机置零，保留单元乘以 $\frac{1}{1-p}$ | 原样直通，不置零、不缩放 |
| `nn.BatchNorm1d/2d/3d` | 用当前 mini-batch 的 $\mu_B,\sigma_B^2$ 标准化，并用 EMA 更新 running 统计量 | 用累积的 `running_mean` / `running_var` 标准化，**不更新** |
| `DropPath` / Stochastic Depth | 按概率跳过残差分支 | 全部保留 |
| `nn.LSTM` / `GRU` 的 `dropout` | 层间 Dropout 生效 | 关闭 |
| 自定义模块 | 只有你写了 `if self.training:` 才有区别 | 同上 |

> [!note] 例外
> 若构造 BN 时设了 `track_running_stats=False`，它没有 running 统计量，**eval 时也会用当前 batch 统计量**，此时 `train()` / `eval()` 对它的数值行为没有影响。遇到这种配置不要指望 `eval()` 能"冻结"统计量。

#### 5.4.2 Dropout：训练随机丢弃，评估直通

训练时对每个神经元输出引入伯努利掩码 $m\sim\mathrm{Bernoulli}(1-p)$，并**在训练阶段就缩放**（Inverted Dropout）：

$$
\tilde h = \frac{m\odot h}{1-p}
\quad\Longrightarrow\quad
\mathbb{E}[\tilde h]=h
$$

因为期望已经在训练时对齐，评估时直接用完整网络、**不做任何缩放**即可。

单点算例：$h=[1.0,\ 2.0]$，$p=0.5$，某次掩码 $m=[1,\ 0]$。

| 阶段 | 计算 | 输出 |
|------|------|------|
| 训练 | $[1.0\times\frac{1}{0.5},\ 2.0\times0]$ | $[2.0,\ 0.0]$ |
| 评估 | 直通 | $[1.0,\ 2.0]$ |

> [!tip] "eval 相当于按保留概率缩放权重"是什么意思
> 早期**非 Inverted** 的 Dropout 在训练时不缩放，而是在推理时把输出乘以 $(1-p)$，以匹配训练时的期望——这等价于把下一层的权重整体乘以 $(1-p)$。现代框架（含 PyTorch）把缩放提前到训练阶段（乘 $\frac{1}{1-p}$），所以推理阶段直接直通，无需任何缩放。

#### 5.4.3 BatchNorm：训练"写"统计量，评估"读"统计量

设某 BN 层 `running_mean = 0`（初始值），PyTorch 的 BN `momentum = 0.1`：

$$
\text{running\_mean} \leftarrow (1-0.1)\cdot\text{running\_mean} + 0.1\cdot\mu_B
$$

| 阶段 | 第 1 个 batch（$\mu_B=1.0$） | 第 2 个 batch（$\mu_B=2.0$） |
|------|------------------------------|------------------------------|
| train | 用 $\mu_B=1.0$ 标准化；running_mean 更新为 $0.9\times0+0.1\times1.0=0.1$ | 用 $\mu_B=2.0$ 标准化；running_mean 更新为 $0.9\times0.1+0.1\times2.0=0.29$ |
| eval | 用 `running_mean=0.29` 标准化；**不更新** | 仍用 0.29；**不更新** |

两个直接后果：

1. **忘了 `eval()` → 指标抖动**：评估时每个 batch 用自己的 $\mu_B,\sigma_B^2$，结果依赖 batch 大小和组成；最后一个 batch 很小或只有 1 个样本时，$\sigma_B^2\approx0$，输出会严重失真。
2. **忘了 `eval()` → 统计量被推理数据污染**：验证/测试的每个 batch 都会按上面的 EMA 改写 `running_mean/running_var`。`momentum=0.1` 意味着约 10 个 batch 就能把旧值"洗掉"大半，模型的长期统计记忆会混入验证集分布。

> [!warning] 两个 `momentum` 含义相反
> - 优化器的 `momentum=0.9`：梯度记忆长度，**越大记得越久**。
> - BatchNorm 的 `momentum=0.1`：running 统计量的更新率，**越大忘得越快**（0.1 表示新 batch 占 10%）。
> 不要因为名字相同就套用同一套直觉。

#### 5.4.4 `eval()` 与 `torch.no_grad()` 是两件完全不同的事

| 操作 | 管什么 | 不管什么 |
|------|--------|----------|
| `model.eval()` | **层的行为**：Dropout 关闭、BN 读 running 统计量 | 不关闭梯度图；仍可 `backward()`，仍会占显存 |
| `with torch.no_grad()` | **autograd 是否记录运算**：不建图、省显存、加速 | 不改变 Dropout / BN 的行为 |
| `param.requires_grad_(False)` | 参数是否累积梯度 | 不停止 BN 更新 running 统计量，也不等于 `eval()` |

几个容易踩的点：

- 验证/测试的标准组合是 **`model.eval()` + `torch.no_grad()`**：前者保证数值行为正确，后者保证不浪费显存。
- 做**显著性图、对抗样本、梯度惩罚**时，需要 `eval()` 但**不能**加 `no_grad()`——你要的就是梯度。
- BN 更新 running 统计量是 buffer 赋值，**不是**梯度运算，所以 `no_grad()` 阻止不了它；只有 `eval()` 能让它停止更新。
- `requires_grad=False` 只冻结参数，BN 若仍在 `train()` 模式，照样用 batch 统计量并更新 running 统计量。

#### 5.4.5 完整训练 / 验证骨架（逐行注明位置理由）

```python
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Net().to(device)                 # Net 内含 Dropout / BatchNorm
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()                        # ①
    total_loss, total = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()            # ②
        logits = model(x)                # ③
        loss = criterion(logits, y)
        loss.backward()                  # ④
        optimizer.step()                 # ⑤

        total_loss += loss.item() * x.size(0)   # ⑥
        total += x.size(0)
    return total_loss / total


@torch.no_grad()                         # ⑦
def evaluate(model, loader, criterion, device):
    model.eval()                         # ⑧
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        correct += logits.argmax(1).eq(y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


best_acc = 0.0
for epoch in range(epochs):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)  # ⑨
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)               # ⑩

    print(f"epoch {epoch}: train {train_loss:.4f} | "
          f"val {val_loss:.4f} | acc {val_acc:.4f}")

    if val_acc > best_acc:               # ⑪
        best_acc = val_acc
        torch.save(model.state_dict(), "best.pth")
```

逐行说明：

| 编号 | 位置 | 为什么必须在这里 |
|------|------|------------------|
| ① | 每个 epoch 训练循环的**最开头** | 必须在第一次前向之前切到训练行为；放在 batch 循环里反复调用虽无害，但语义混乱 |
| ② | `backward()` **之前** | 清空上一轮梯度；注意它不清动量缓冲和 BN 的 running 统计量 |
| ③ | 训练前向 | 此时 Dropout 生效、BN 用 batch 统计量并更新 running 统计量 |
| ④ | 训练反向 | 训练阶段**绝不能**包在 `no_grad()` 里，否则无法计算梯度 |
| ⑤ | `backward()` **之后** | 用刚算出的梯度更新参数 |
| ⑥ | 累加统计量时 | `.item()` 把 0 维 Tensor 转成 Python float，切断计算图，避免显存泄漏 |
| ⑦ | 整个验证函数的**装饰器** | 让函数体内所有前向都不建图；这是梯度层面的开关，与 ⑧ 互补 |
| ⑧ | 验证前向的**最前面** | 必须在第一个验证 batch 前切到评估行为，否则第一批就已经污染 running 统计量 |
| ⑨ | 每轮训练入口 | 函数内部第一行就是 `model.train()`，确保从验证模式恢复 |
| ⑩ | 每轮验证入口 | 函数内部第一行就是 `model.eval()`，确保训练模式被关掉 |
| ⑪ | 保存最佳模型前 | `state_dict` 里包含 BN 的 `running_mean/var`，它们只在 `train()` 模式下被正确累积 |

> [!tip] "验证完要不要手动切回 `train()`？"
> 如果下一轮仍然调用 `train_one_epoch()`，它会自己执行 `model.train()`，不必手写；但如果你在验证之后直接插入一段训练代码，就必须先显式切回。

#### 5.4.6 常见坑与自检清单

| 坑 | 现象 | 根因 | 修法 |
|----|------|------|------|
| 评估忘 `eval()` | 指标每次不同、偏低 | Dropout 仍随机、BN 用 batch 统计量 | 评估前 `model.eval()` |
| 评估忘 `eval()`（BN 场景） | 推理结果随 batch 组成变化；单样本几乎失效 | batch 统计量取代 running 统计量 | 同上；单样本时尤其明显 |
| 评估忘 `eval()`（长时间） | 训练好的 BN 统计量"漂移" | 验证 batch 一直在更新 running 统计量 | 同上 |
| 验证后忘 `train()` | 后续训练收敛慢、训练指标异常 | Dropout 被关、BN 不再更新统计量 | 训练循环开头 `model.train()` |
| `eval()` 当成 `no_grad()` | 显存仍高、速度慢 | `eval()` 只关层行为，不关计算图 | 再包 `with torch.no_grad():` |
| `no_grad()` 当成 `eval()` | 指标仍抖动 | 计算图关了，但 Dropout/BN 行为没变 | 两个都要，顺序无所谓 |
| 冻结参数后以为不用 `eval()` | BN 统计量仍被改写 | `requires_grad=False` 不冻结 buffer 更新 | 冻结层单独 `eval()` |
| 加载 `state_dict` 后直接推理 | 结果不对 | 模型默认处于 `train()` 模式 | `load_state_dict` 后立刻 `model.eval()` |
| 父模块 `train()` 覆盖子模块设置 | 局部冻结失效 | `train()` 递归传播 | 先 `model.train()`，再对子模块单独 `eval()` |

自检小实验（可直接跑）：

```python
bn = model.bn1                                # 任取一个 BatchNorm 层
model.eval()
before = bn.running_mean.clone()
with torch.no_grad():
    model(torch.randn(4, 3, 32, 32))
print(torch.equal(before, bn.running_mean))   # True：eval 下统计量不变

model.train()
with torch.no_grad():
    model(torch.randn(4, 3, 32, 32))
print(torch.equal(before, bn.running_mean))   # False：train 下即使 no_grad 也会更新
```

> [!important] 一句话总结
> `train()` / `eval()` 管**层的行为**，`no_grad()` 管**梯度图**。验证 = `eval()` + `no_grad()`；训练 = `train()` + 正常梯度。两者混淆，就会出现"指标抖动""显存爆炸""统计量被污染"这三类经典问题。

---

## 6. 常用网络层

### 6.1 nn.Linear（全连接层）

```python
nn.Linear(in_features, out_features, bias=True)
# 输入:  [*, in_features]   例如 [batch, 10]
# 输出:  [*, out_features]  例如 [batch, 3]
# 内部:  y = x @ W^T + b
#   W: [out_features, in_features]
#   b: [out_features]
```

> 用于 MLP 的基本单元。详见 [[MLP-DNN完整流程详解]]。

### 6.2 nn.Conv2d（二维卷积层）

```python
nn.Conv2d(
    in_channels,       # 输入通道数（如 RGB=3）
    out_channels,      # 卷积核个数（输出通道数）
    kernel_size,       # 核大小，int 或 (h, w)
    stride=1,
    padding=0,         # 可为 int 或 (h, w)，'same' 需 stride=1
    dilation=1,
    groups=1,          # 分组卷积，groups=in_channels 即 DepthwiseConv
    bias=True
)
# 输入: [batch, in_channels, H, W]
# 输出: [batch, out_channels, H_out, W_out]
#   H_out = (H + 2*padding - dilation*(kernel-1) - 1) // stride + 1
```

```python
conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
x = torch.randn(4, 3, 32, 32)
out = conv(x)          # [4, 16, 32, 32]   padding=1 保持尺寸
```

详见 [[CNN完整流程详解]]。

### 6.3 nn.BatchNorm2d（批归一化）

```python
nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
# 输入: [batch, num_features, H, W]
# 作用: 对每个通道在 (batch, H, W) 维度上归一化
# 训练时: 用当前 batch 的均值/方差，并更新 running_mean/running_var
# 评估时: 用累计的 running_mean/running_var
# 可学习参数: gamma(weight) [num_features], beta(bias) [num_features]
# buffers(非参数): running_mean, running_var
```

> [!warning] BatchNorm 的 train/eval 行为不同
> 这也是为什么必须正确切换 `model.train()` / `model.eval()` 的核心原因之一。评估时若仍用 batch 统计量，单样本推理结果会严重失真。完整机制见 [[#5.4 model.train() 与 model.eval() 详解]]。

### 6.4 其他常用层速查

| 层 | 类名 | 输入形状 | 关键参数 |
|----|------|----------|----------|
| 全连接 | `nn.Linear` | `[*, in]` | `in_features, out_features` |
| 1D 卷积 | `nn.Conv1d` | `[B, C, L]` | 同 Conv2d |
| 2D 卷积 | `nn.Conv2d` | `[B, C, H, W]` | kernel, stride, padding |
| 2D 池化 | `nn.MaxPool2d` / `nn.AvgPool2d` | `[B, C, H, W]` | kernel, stride |
| 自适应池化 | `nn.AdaptiveAvgPool2d(output_size)` | `[B, C, H, W]` | 输出尺寸，自动算 stride |
| BN(1D/2D/3D) | `nn.BatchNormNd` | 对应维度 | `num_features` |
| LayerNorm | `nn.LayerNorm` | `[*]` | `normalized_shape` |
| Dropout | `nn.Dropout(p)` | 任意 | `p` 丢弃概率 |
| RNN/LSTM/GRU | `nn.LSTM` | `[seq, batch, feat]` 或 `[batch, ...]` | `input_size, hidden_size, num_layers` |
| Embedding | `nn.Embedding` | 索引 `[*,]` | `num_embeddings, embedding_dim` |

> [!tip] 激活函数一般作为独立层或函数
> `nn.ReLU()` / `nn.Sigmoid()` / `nn.Tanh()` / `nn.GELU()` / `nn.LeakyReLU()` 既可作为 Module 放进 Sequential，也可用函数式 `F.relu(x)`。

---

## 7. 损失函数

损失函数衡量预测与真实标签的差距，是反向传播的起点。**类比小车的"误差信号"——它告诉追溯系统最终偏差有多大。**

```python
import torch.nn as nn
import torch.nn.functional as F
```

### 7.1 适用场景对比表

| 损失函数 | 类名 | 任务类型 | 输入形状 | 注意事项 |
|----------|------|----------|----------|----------|
| 交叉熵（多分类） | `nn.CrossEntropyLoss` | 多分类 | pred `[N, C]`, target `[N]`(int) | **内含 softmax**，不要再加 softmax！pred 为原始 logits |
| 负对数似然 | `nn.NLLLoss` | 多分类 | log_prob `[N, C]`, target `[N]` | 需先 `F.log_softmax` |
| 二分类交叉熵 | `nn.BCELoss` | 二分类/多标签 | pred `[N, *]`(prob∈0~1), target 同形 | pred 必须是概率（已过 sigmoid） |
| 二分类交叉熵(带logits) | `nn.BCEWithLogitsLoss` | 二分类/多标签 | pred `[N, *]`(logits), target 同形 | **内含 sigmoid**，更数值稳定，推荐 |
| 均方误差 | `nn.MSELoss` | 回归 | pred, target 同形 | 默认对元素求平均 |
| 平均绝对误差 | `nn.L1Loss` | 回归 | pred, target 同形 | 对离群点更鲁棒 |
| Smooth L1 | `nn.SmoothL1Loss` | 回归/检测 | pred, target 同形 | 小误差用 L2，大误差用 L1 |

### 7.2 代码示例

```python
# ===== 多分类（运镜小车：识别 6 种运动模式）=====
logits = torch.randn(16, 6)            # [batch, num_classes]  未过 softmax
target = torch.randint(0, 6, (16,))    # [batch]  类别索引

criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)       # 内部自动 softmax + NLL

# ===== 二分类（判断是否需要刹车）=====
logits = torch.randn(16)               # [batch]  原始 logits
target = torch.randint(0, 2, (16,)).float()

criterion = nn.BCEWithLogitsLoss()     # 推荐！内部含 sigmoid
loss = criterion(logits, target)

# 若用 BCELoss，必须先 sigmoid：
# loss = nn.BCELoss()(torch.sigmoid(logits), target)

# ===== 回归（预测下一时刻的速度）=====
pred = torch.randn(16, 1)
target = torch.randn(16, 1)

criterion = nn.MSELoss()
loss = criterion(pred, target)         # 默认 reduction='mean'
```

> [!danger] CrossEntropyLoss 的两大陷阱
> 1. **不要在模型末尾加 Softmax**：`CrossEntropyLoss` 内部已做 `log_softmax`。加了会导致双重 softmax，概率全趋近均匀。
> 2. **target 是类别索引（int64），不是 one-hot**：`target` 形状 `[N]`，值在 `[0, C)`。若你的标签是 one-hot，需用 `target.argmax(dim=1)` 转换。

> [!tip] reduction 参数
> 多数损失函数有 `reduction`：`'mean'`（默认，标量）/`'sum'`/`'none'`（逐元素，用于自定义加权）。

---

## 8. 训练循环模板

> [!abstract] 训练循环 = 小车的调试流程
> 1. **采集数据**（DataLoader 取 batch）；
> 2. **分析误差**（前向 + loss）；
> 3. **追溯归因**（backward 算梯度）；
> 4. **调整参数**（optimizer.step）；
> 5. **验证效果**（eval 循环评估）。

### 8.1 训练循环流程图

```mermaid
graph TD
    Start["开始 epoch"] --> Zero["optimizer.zero_grad()<br/>清零梯度"]
    Zero --> Fwd["前向: output = model(x)"]
    Fwd --> Loss["计算 loss = criterion(output, y)"]
    Loss --> Bwd["loss.backward()<br/>反向传播算梯度"]
    Bwd --> Step["optimizer.step()<br/>更新参数"]
    Step --> Next{还有 batch?}
    Next -->|是| Zero
    Next -->|否| Eval["切换 model.eval()<br/>验证集评估"]
    Eval --> Train2["切换 model.train()<br/>下一 epoch"]
    Train2 --> End{达到 epoch 数?}
    End -->|否| Start
    End -->|是| Done["训练完成"]

    style Zero fill:#fde68a
    style Bwd fill:#bbf7d0
    style Step fill:#bfdbfe
    style Eval fill:#fecaca
```

### 8.2 完整 train / eval 模板

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = SimpleNet(in_features=10, hidden=32, num_classes=3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=32, shuffle=False)

num_epochs = 10

for epoch in range(num_epochs):
    # ---------- 训练阶段 ----------
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)        # 数据移到设备

        optimizer.zero_grad()                    # 1. 清零梯度
        logits = model(x)                        # 2. 前向
        loss = criterion(logits, y)              # 3. 计算 loss
        loss.backward()                          # 4. 反向
        optimizer.step()                         # 5. 更新参数

        # 统计指标
        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    train_loss = running_loss / total
    train_acc  = correct / total

    # ---------- 验证阶段 ----------
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():                        # 推理不算梯度
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            val_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)

    val_loss /= total
    val_acc  = correct / total

    print(f"Epoch {epoch+1}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
```

> [!tip] 评估循环的三件套
> 1. `model.eval()` —— 关闭 Dropout / BN 用全局统计量；
> 2. `with torch.no_grad():` —— 不建图、省内存；
> 3. 验证完若继续训练，记得切回 `model.train()`。
>
> 这三件事各自管什么、为什么不能互相替代，见 5.4.4 小节。

> [!example] metrics 计算通用模式
> ```python
> # 累加式统计（适配任意 batch 大小）
> running_metric += metric_batch * batch_size
> final_metric = running_metric / total_samples
> ```
> 注意 `loss.item()` 把标量 Tensor 转成 Python float，否则会保留计算图导致内存泄漏。

---

## 9. 模型保存与加载

### 9.1 推荐：state_dict 方式

```python
# ===== 保存（只存参数，推荐）=====
torch.save(model.state_dict(), 'model_weights.pth')

# ===== 加载 =====
model = SimpleNet(10, 32, 3)             # 先实例化同结构的模型
model.load_state_dict(torch.load('model_weights.pth'))
model.eval()                              # 推理前切换
```

> [!note] state_dict vs 整个模型
> - `torch.save(model.state_dict(), ...)`：只存参数（权重、bias、BN 的 running stats）。**推荐**，跨版本/跨环境更稳健。
> - `torch.save(model, ...)`：存整个模型（含类定义）。依赖源码路径，**不推荐**用于跨环境部署。

### 9.2 保存训练检查点（可恢复训练）

```python
# 保存 checkpoint
checkpoint = {
    'epoch': epoch,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'loss': train_loss,
}
torch.save(checkpoint, 'ckpt.pth')

# 恢复
ckpt = torch.load('ckpt.pth')
model.load_state_dict(ckpt['model_state'])
optimizer.load_state_dict(ckpt['optimizer_state'])
start_epoch = ckpt['epoch']
```

### 9.3 部分加载与严格匹配

```python
# strict=False 允许 key 不完全匹配（用于迁移学习、改了最后一层）
model.load_state_dict(torch.load('weights.pth'), strict=False)
# 会打印 missing_keys / unexpected_keys

# 跨设备加载
model.load_state_dict(torch.load('w.pth', map_location='cpu'))  # GPU 模型加载到 CPU
model.load_state_dict(torch.load('w.pth', map_location='cuda')) # CPU 模型加载到 GPU
```

> [!warning] load_state_dict 返回的是 IncompatibleKeys 对象
> 它包含 `missing_keys` 和 `unexpected_keys`。生产代码建议检查：
> ```python
> missing, unexpected = model.load_state_dict(state, strict=False)
> assert not unexpected, f"多余 key: {unexpected}"
> ```

### 9.4 模型保存加载决策图

```mermaid
graph TD
    Q1{要保存什么?}
    Q1 -->|只推理用| S1["save state_dict"]
    Q1 -->|可恢复训练| S2["save checkpoint<br/>(含 optimizer)"]
    Q1 -->|迁移学习| S3["save state_dict<br/>load 时 strict=False"]

    S1 --> L1["load_state_dict<br/>→ model.eval()"]
    S2 --> L2["load_state_dict +<br/>optimizer.load_state_dict"]
    S3 --> L3["load_state_dict(strict=False)<br/>替换最后几层重新训练"]

    style S1 fill:#bbf7d0
    style S2 fill:#bfdbfe
    style S3 fill:#fde68a
```

---

## 10. GPU 使用

### 10.1 基本设备迁移

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型和数据都要 .to(device)
model = model.to(device)
for x, y in loader:
    x, y = x.to(device), y.to(device)
    ...
```

> [!danger] 模型与数据必须在同一设备
> 模型在 GPU、输入在 CPU（或反之）会报 `RuntimeError: Expected all tensors to be on the same device`。最常见的跨设备 bug。

### 10.2 DataParallel（单机多卡）

```python
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model = model.to(device)

# 注意：DataParallel 后，state_dict 的 key 会多 'module.' 前缀
# 保存时建议去掉前缀：
torch.save(model.module.state_dict(), 'w.pth')
```

> [!note] DataParallel vs DistributedDataParallel
> - `DataParallel`：单进程多线程，简单但效率低、受 GIL 影响，已被官方标记不推荐。
> - `DistributedDataParallel(DDP)`：多进程，效率高，推荐的生产级方案，但需要 `torchrun` / `init_process_group` 等样板代码。

### 10.3 CUDA 内存管理

```python
# 查看显存
torch.cuda.memory_allocated()      # 当前已分配 (bytes)
torch.cuda.memory_reserved()       # 当前缓存池
torch.cuda.max_memory_allocated()  # 峰值

# 手动清空缓存（一般不用，PyTorch 会自动管理）
torch.cuda.empty_cache()

# 释放显存的真正方法：让无用的 Tensor 离开作用域
# 或 del 大对象后再 empty_cache
del big_tensor
torch.cuda.empty_cache()

# 指定卡
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
# 或代码内
torch.cuda.set_device(0)
```

> [!warning] OOM（Out Of Memory）排查清单
> 1. 减小 batch_size；
> 2. 检查是否有 `.detach()` / `no_grad` 漏写，导致计算图累积；
> 3. 检查是否把 `loss` 累加进 list 时没 `.item()`，保留了一堆计算图；
> 4. 用 `torch.cuda.max_memory_allocated()` 定位峰值；
> 5. 混合精度训练（`torch.cuda.amp`）可减半显存。

---

## 11. 常见陷阱与解决方案

| # | 陷阱 | 现象/报错 | 解决方案 |
|---|------|-----------|----------|
| 1 | 忘记 `optimizer.zero_grad()` | loss 不降反升，梯度越来越大 | 每次 `backward()` 前调用 `zero_grad()` |
| 2 | 维度不匹配 | `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | 检查 `Linear` 的 `in_features` 与输入最后一维 |
| 3 | device 不一致 | `RuntimeError: Expected all tensors on same device` | 模型和输入都 `.to(device)` |
| 4 | CrossEntropyLoss 加了 Softmax | 训练不收敛，acc 停在随机水平 | 删掉模型末尾的 Softmax，直接输出 logits |
| 5 | target 用 one-hot | `RuntimeError: 1D target tensor expected` | `target.argmax(1)` 转成类别索引 |
| 6 | 评估忘 `model.eval()` | 验证 acc 忽高忽低，BN/Dropout 行为异常 | 验证前 `eval()`，验证后 `train()` |
| 7 | 推理忘 `no_grad` | 显存暴涨、速度慢 | `with torch.no_grad():` 包裹推理 |
| 8 | `*` 当矩阵乘 | 形状对不上或结果错误 | 矩阵乘用 `@`，逐元素才用 `*` |
| 9 | in-place 操作破坏 autograd | `RuntimeError: a leaf Variable ... in-place` | 避免对 `requires_grad` 的叶子做 `_` 操作 |
| 10 | loss 没 `.item()` 累加 | 显存泄漏、保留整个计算图 | `loss.item()` 转成 float 再累加 |
| 11 | DataLoader 忘 `shuffle` | 训练效果差（数据有顺序） | 训练集 `shuffle=True` |
| 12 | view 改不连续 Tensor | `RuntimeError: view size is not compatible` | 用 `reshape` 或先 `.contiguous()` |
| 13 | 学习率过大/过小 | loss 爆 NaN / 下降极慢 | 用 `lr` finder 或换 `Adam` 默认 1e-3 |
| 14 | `nn.ModuleList` 误用 list | 参数不更新、保存时丢失 | 用 `nn.ModuleList` 而非原生 list |
| 15 | grad 累加误解 | 反复 backward 梯度翻倍 | 理解累加语义，配合 `zero_grad` |

> [!example] 调试技巧：打印形状
> 深度学习调试 80% 是查形状。养成在每个层后打印 `.shape` 的习惯：
> ```python
> def forward(self, x):
>     x = self.conv1(x); print('conv1:', x.shape)
>     x = self.bn1(x);   print('bn1:',   x.shape)
>     ...
> ```

---

## 12. 关键概念速查表

| 概念 | 一句话解释 | 关键 API |
|------|-----------|----------|
| Tensor | 多维数组，PyTorch 的基本数据结构 | `torch.tensor`, `.shape`, `.dtype`, `.device` |
| dtype | 数据类型，模型常用 float32 | `.to(torch.float32)`, `.float()` |
| 广播 | 不同形状按规则自动对齐运算 | 自动触发，规则同 NumPy |
| 计算图 | 记录前向操作的有向无环图 | 自动构建，`backward()` 后释放 |
| requires_grad | 标记是否需要对该 Tensor 求导 | `x.requires_grad_(True)` |
| backward | 反向传播，计算梯度填入 `.grad` | `loss.backward()` |
| grad | 存储梯度（累加） | `x.grad`, `optimizer.zero_grad()` |
| detach | 从计算图剥离 | `y.detach()` |
| no_grad | 关闭自动求导上下文 | `with torch.no_grad():` |
| nn.Module | 网络组件基类 | `__init__` + `forward` |
| parameters | 可学习参数迭代器 | `model.parameters()` |
| state_dict | 参数字典（含 buffer） | `model.state_dict()` |
| optimizer | 优化器，用梯度更新参数 | `torch.optim.Adam`, `.step()`, `.zero_grad()` |
| criterion | 损失函数 | `nn.CrossEntropyLoss()` |
| train/eval | 模式切换，影响 Dropout/BN | `model.train()`, `model.eval()` |
| DataLoader | 批量数据加载器 | `DataLoader(ds, batch_size, shuffle)` |
| to(device) | 迁移到 CPU/GPU | `model.to(device)`, `x.to(device)` |

---

## 13. 核心数据流全景图

把前面所有概念串成一张图，便于建立整体认知：

```mermaid
graph LR
    subgraph 数据准备
        D1[原始数据] --> D2[Dataset]
        D2 --> D3[DataLoader<br/>batch + shuffle]
    end

    subgraph 前向
        D3 --> X["x.to(device)"]
        X --> M["model(x)<br/>nn.Module + 各层"]
        M --> L["criterion(logits, y)<br/>loss"]
    end

    subgraph 反向
        L --> B["loss.backward()<br/>autograd 算梯度"]
        B --> G[".grad 累加到叶子"]
        G --> Z["optimizer.zero_grad()<br/>(下一轮开头)"]
        Z --> S["optimizer.step()<br/>更新参数"]
    end

    subgraph 推理
        M2["model.eval()"] --> INF["with no_grad:<br/>model(x)"]
    end

    S -.循环.-> X
    X -.训练结束.-> M2

    style L fill:#fecaca
    style B fill:#bbf7d0
    style S fill:#bfdbfe
```

---

## 14. 下一步学习

本笔记覆盖了 PyTorch 的核心地基。掌握后，建议沿以下路径深入：

1. **跑通第一个完整流程** → [[MLP-DNN完整流程详解]]
   用一个多层感知机（MLP）把"数据→模型→训练→评估→保存"全链路走一遍，把本笔记的概念落到实处。

2. **进入卷积世界** → [[CNN完整流程详解]]
   学习 Conv2d、Pool、感受野、经典结构（LeNet/VGG/ResNet），处理图像与小车相机数据。

3. **吃透梯度从哪来** → [[反向传播详解]]
   深入 autograd 的链式法则、计算图细节、梯度消失/爆炸、各种激活函数的导数特性。

4. **选对优化器** → [[优化器对比]]
   对比 SGD / Momentum / Adam / AdamW 等优化器的原理、调参经验、适用场景。

> [!quote] 学习建议
> 不要只看不练。把本笔记的每个代码块都在本地跑一遍，故意制造几个报错（维度不匹配、device 不一致）并亲自修复——**踩过的坑才是你的知识**。运镜小车的调试也是如此：只有亲手调过参数、看过 loss 曲线起伏，才能真正理解每个环节的意义。

---

> [!summary] 一页纸总结
> PyTorch 三件套：**Tensor（数据）+ autograd（求导）+ nn.Module（建模）**。训练循环五步：`zero_grad → forward → loss → backward → step`。推理三件套：`eval + no_grad + to(device)`。记住这八条，你就握住了 PyTorch 的方向盘。
