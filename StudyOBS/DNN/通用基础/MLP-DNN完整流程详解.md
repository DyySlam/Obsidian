---
tags:
  - 深度学习
  - DNN
  - MLP
  - 基础
  - PyTorch
created: 2026-07-22
aliases:
  - 多层感知机
  - 全连接网络
  - 深度神经网络
---

# MLP / DNN 完整流程详解

> [!abstract] 概述
> 本文详细拆解 **多层感知机（MLP / DNN）** 从数据到训练完成的完整 6 步流程。以手写数字识别（MNIST）为例，配合 PyTorch 代码和数学公式，逐步讲清每一步在做什么、为什么这么做。

## 流程总览

```mermaid
flowchart TD
    S1["第1步: 数据整容<br/>预处理 & 展平"] --> S2["第2步: 搭骨架<br/>定义层结构"]
    S2 --> S3["第3步: 前向传播<br/>正向算一遍"]
    S3 --> S4["第4步: 计算损失<br/>算账"]
    S4 --> S5["第5步: 反向传播<br/>算梯度"]
    S5 --> S6["第6步: 更新参数<br/>下山迈步"]
    S6 -->|循环 Epoch| S3
    S6 -->|训练完成| DONE["模型可用"]

    style S1 fill:#e1f5fe
    style S2 fill:#f3e5f5
    style S3 fill:#e8f5e9
    style S4 fill:#fff3e0
    style S5 fill:#fce4ec
    style S6 fill:#f1f8e9
    style DONE fill:#c8e6c9
```

> [!tip] DNN vs CNN 核心区别
> 普通 DNN 把输入"拉直"成一维向量，丢失空间结构；CNN 通过卷积核保留空间信息。这是两者最本质的差异。

---

## 第 1 步：数据"整容"（预处理 & 展平）

### 1.1 为什么要展平？

普通 DNN 只认一维向量，看不懂二维结构。

> [!example] 生活类比
> 把一张 28x28 的手写数字图想象成 28 行 28 列的棋盘。DNN 是一个"只会读一行字"的机器人——你必须把棋盘上所有格子按顺序排成一条长龙（784 个格子），它才能处理。
>
> 而 CNN 像一个"会拿放大镜扫描棋盘"的机器人，能直接看懂棋盘上的空间图案。

**展平操作：**

$$
X \in \mathbb{R}^{28 \times 28} \quad \longrightarrow \quad x_{flat} \in \mathbb{R}^{784}
$$

就是把 28 行 28 列的像素，按行首尾相接，拉成一条 784 个数字的长条。

### 1.2 归一化（Normalization）

$$
x_{norm} = \frac{x - \mu}{\sigma}
$$

> [!warning] 不归一化会怎样？
> 如果输入值很大（比如像素值 0~255），经过多层乘法累加后，数值会爆炸式增长，梯度也会跟着爆炸（变成 NaN），训练直接崩溃。


对于图像数据，通常有两种做法：

| 方法 | 公式 | 效果 |
|------|------|------|
| 简单缩放 | $x / 255$ | 映射到 [0, 1] |
| 标准化 | $(x - \mu) / \sigma$ | 均值为 0，标准差为 1（推荐） |

### 1.3 数据划分与批次（Batch）

| 概念  | 说明         | 类比                              |
| --- | ---------- | ------------------------------- |
| 训练集 | 模型学习用的数据   | 学生做练习题                          |
| 验证集 | 调超参数、监控过拟合 | 模拟考试———在模型训练过程中频繁的调用，每个Epoch跑一次 |
| 测试集 | 最终评估，只跑一次  | 期末考试                            |

> [!important] 为什么要分批（Batch）？
> 1. 一次性计算 60000 张图，内存吃不消
> 2. 小批量梯度带有随机噪声，能帮助跳出局部最优
> 3. GPU 并行计算效率最高在 batch_size = 32~256 之间

### 1.4 代码实现

```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# === 第1步：数据预处理 ===
transform = transforms.Compose([
    transforms.ToTensor(),                          # PIL Image → Tensor，自动缩放到 [0, 1]
    transforms.Normalize((0.1307,), (0.3081,))      # MNIST 的均值和标准差
])

# 加载 MNIST 数据集
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 创建数据加载器（自动分批 + 打乱）
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 展平：在训练循环中将 28x28 拉直为 784
# for data, target in train_loader:
#     data = data.view(-1, 784)  # 或 data.flatten(1)
```

---

## 第 2 步：搭骨架（定义层结构）

### 2.1 线性层（Linear / Dense）

线性层是 DNN 唯一的计算核心，公式：

$$
y = Wx + b
$$

| 符号 | 含义 | 形状 |
|------|------|------|
| $W$ | 权重矩阵 | $(out, in)$ |
| $b$ | 偏置向量 | $(out,)$ |
| $x$ | 输入向量 | $(in,)$ |
| $y$ | 输出向量 | $(out,)$ |

> [!example] 生活类比
> 把线性层想象成一个"评审团"：
> - 输入 $x$ 是证据材料（784 条证据）
> - 权重 $W$ 是每个评审员对不同证据的重视程度
> - 偏置 $b$ 是评审员的固有偏好
> - 输出 $y$ 是每个评审员的初步评分

### 2.2 激活函数

> [!warning] 没有非线性 = 没有深度
> 如果去掉所有激活函数，多层线性层会坍缩成一层：
>
> $$y = W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2) = W'x + b'$$
>
> 不管你叠多少层，效果跟一层完全一样，深度就失去了意义。
>
> 类比：运镜小车如果只能走直线，不管叠加多少段直线路径，最终还是走了一条直线。只有加入"转弯"（非线性），才能走出复杂路径。

常用激活函数对比：

| 激活函数 | 公式 | 优点 | 缺点 | 常用场景 |
|----------|------|------|------|----------|
| ReLU | $\max(0, x)$ | 计算快、不饱和 | 可能"死亡" | 隐藏层（默认选择） |
| Sigmoid | $\frac{1}{1+e^{-x}}$ | 输出 (0,1) | 梯度消失 | 二分类输出层 |
| Tanh | $\frac{e^x-e^{-x}}{e^x+e^{-x}}$ | 输出 (-1,1) | 梯度消失 | RNN |
| LeakyReLU | $\max(0.01x, x)$ | 解决死亡 ReLU | 需调参 | 深层网络 |

### 2.3 权重初始化

> [!important] 为什么不能全初始化为 0？
> 如果所有权重相同，所有神经元在反向传播时收到相同的梯度，永远学到相同的特征——这叫**对称性问题**。
>


常用初始化方法：

| 方法 | 公式 | 适用场景 |
|------|------|----------|
| Xavier | $W \sim U\left(-\sqrt{\frac{6}{in+out}}, \sqrt{\frac{6}{in+out}}\right)$ | Sigmoid / Tanh |
| He / Kaiming | $W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{in}}\right)$ | ReLU |

> [!note] PyTorch 默认初始化
> `nn.Linear` 默认使用 Kaiming 均匀分布初始化，大多数情况下不需要手动设置。

### 2.4 网络架构设计

以 MNIST 手写数字识别为例：

```
输入(784) → Linear(784, 256) → ReLU → Linear(256, 128) → ReLU → Linear(128, 10) → 输出(Logits)
```

```mermaid
graph LR
    Input["输入层<br/>784 维"] --> FC1["Linear(784→256)<br/>+ ReLU"]
    FC1 --> FC2["Linear(256→128)<br/>+ ReLU"]
    FC2 --> FC3["Linear(128→10)<br/>无激活"]
    FC3 --> Output["输出层<br/>10 维 Logits"]

    style Input fill:#e1f5fe
    style FC1 fill:#f3e5f5
    style FC2 fill:#f3e5f5
    style FC3 fill:#fff3e0
    style Output fill:#e8f5e9
```

设计原则：
- 输入维度 = 特征数（如 784 = 28x28）
- 隐藏层维度通常递减（784 → 256 → 128）
- 输出维度 = 类别数（10 个数字）
- **最后一层不加激活函数**

### 2.5 代码实现

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义三层线性层
        self.fc1 = nn.Linear(784, 256)   # 第一层：784 → 256
        self.fc2 = nn.Linear(256, 128)   # 第二层：256 → 128
        self.fc3 = nn.Linear(128, 10)    # 输出层：128 → 10
        self.relu = nn.ReLU()            # 激活函数

    def forward(self, x):
        x = self.relu(self.fc1(x))       # h1 = ReLU(W1·x + b1)
        x = self.relu(self.fc2(x))       # h2 = ReLU(W2·h1 + b2)
        x = self.fc3(x)                  # logits = W3·h2 + b3（不加激活！）
        return x

model = MLP()
print(model)
# MLP(
#   (fc1): Linear(in_features=784, out_features=256, bias=True)
#   (fc2): Linear(in_features=256, out_features=128, bias=True)
#   (fc3): Linear(in_features=128, out_features=10, bias=True)
#   (relu): ReLU()
# )
```

---

## 第 3 步：前向传播（正向算一遍）

### 3.1 数据逐层流动

数据从输入层开始，按定义的骨架逐层流动：

$$
h_1 = \text{ReLU}(W_1 \cdot x + b_1)
$$

$$
h_2 = \text{ReLU}(W_2 \cdot h_1 + b_2)
$$

$$
\text{logits} = W_3 \cdot h_2 + b_3
$$

### 3.2 矩阵维度变化

以 batch_size=64 为例，数据经过每一层后的形状变化：

| 阶段 | 公式 | 张量形状 | 含义 |
|------|------|----------|------|
| 输入 | $x$ | $(64, 784)$ | 64 张图，每张 784 维 |
| 第一层后 | $h_1$ | $(64, 256)$ | 64 张图，每张 256 维特征 |
| 第二层后 | $h_2$ | $(64, 128)$ | 64 张图，每张 128 维特征 |
| 输出 | $\text{logits}$ | $(64, 10)$ | 64 张图，每张 10 个类别的得分 |

> [!note] 理解矩阵乘法
> $h_1 = \text{ReLU}(W_1 \cdot x + b_1)$
> - $W_1$ 形状 $(256, 784)$：256 个"评审员"，每人看 784 个证据
> - $x$ 形状 $(64, 784)$：64 个样本，每个 784 维
> - 结果 $h_1$ 形状 $(64, 256)$：每个样本得到 256 个评分
> - PyTorch 的 `nn.Linear` 自动处理矩阵运算，你只需关心 `in_features` 和 `out_features`

### 3.3 为什么最后一层不加激活？

> [!important] 最后一层裸输出
> 最后一层直接输出 **Logits**（原始分数），不加 ReLU 也不加 Softmax。原因：
> 1. ReLU 会把负分截断为 0，丢失信息
> 2. Softmax 由损失函数 `CrossEntropyLoss` 内部处理（数值更稳定）
> 3. Logits 有正有负是正常的，代表模型对各类别的"偏好程度"

### 3.4 Logits 是什么？

- **Logits** = 未经归一化的原始分数
- 可以是任意实数（正、负、零）
- 分数越高 = 模型越认为属于该类别
- 还不是概率（不保证和为 1，不保证在 0~1 之间）

> [!example] 类比
> Logits 就像运镜小车控制面板上的"原始传感器读数"——温度、湿度、光照各是一个裸数值，还没换算成"是否适合拍摄"的概率。

### 3.5 代码实现

```python
# 前向传播已封装在 model.forward() 中
# 在训练循环中调用：
for data, target in train_loader:
    data = data.view(-1, 784)      # 展平：64x1x28x28 → 64x784
    logits = model(data)            # 前向传播，得到 64x10 的 Logits
    # 接下来计算损失...
```

---

## 第 4 步：计算损失（算账）

### 4.1 分类任务：交叉熵损失

#### Softmax 回顾

Logits 不能直接比较，需要转成概率：

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}
$$

- 分子：把第 $i$ 类的 logit 取指数（确保为正）
- 分母：所有类的 logit 取指数后求和（归一化）
- 结果：每个类别的概率，所有概率之和 = 1

#### 交叉熵公式

$$
L = -\sum_{i=1}^{C} y_i \log(p_i)
$$

对于 one-hot 编码的标签（只有正确类为 1，其余为 0），简化为：

$$
L = -\log(p_{true})
$$

> [!tip] 交叉熵的直觉理解
> - 模型对正确答案越自信（$p_{true}$ 越接近 1），损失越小（趋近 0）
> - 模型对正确答案越无知（$p_{true}$ 越接近 0），损失越大（趋近无穷）
> - 类比：考试答对了但不确定（蒙对的）扣分多；答对了且很确定（真会的）扣分少

### 4.2 CrossEntropyLoss 内部做了什么？

> [!important] 不要手动加 Softmax！
> PyTorch 的 `nn.CrossEntropyLoss` 内部已经集成了 `LogSoftmax + NLLLoss`，直接传入 **Logits** 即可。
>
> 常见错误：先 `F.softmax(logits)` 再传入 `CrossEntropyLoss` → 相当于做了两次 Softmax，模型几乎无法训练。

内部计算流程：

```mermaid
flowchart LR
    Logits["Logits<br/>原始分数"] -->|Softmax| Probs["概率<br/>p1...p10"]
    Probs -->|取对数| LogProbs["Log 概率"]
    LogProbs -->|与标签比较| Loss["Loss<br/>标量"]

    style Logits fill:#fff3e0
    style Probs fill:#e1f5fe
    style LogProbs fill:#f3e5f5
    style Loss fill:#e8f5e9
```

### 4.3 回归任务：MSE

$$
L = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2
$$

- 不需要 Softmax，不需要激活函数
- 直接比较预测值和真实值的差距
- 差距越大，惩罚越大（平方放大）

### 4.4 代码实现

```python
import torch.nn as nn

# 分类任务（手写数字识别）
criterion = nn.CrossEntropyLoss()

# 在训练循环中：
for data, target in train_loader:
    data = data.view(-1, 784)
    logits = model(data)                # 前向传播
    loss = criterion(logits, target)    # 计算损失（传 logits，不是 softmax！）
    print(f"Loss: {loss.item():.4f}")   # 输出标量，比如 2.3026
```

---

## 第 5 步：反向传播（算梯度，拧旋钮）

### 5.1 链式法则回顾

反向传播的本质是**链式法则**——从损失出发，逐层往回算梯度。

$$
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial \text{logits}} \cdot \frac{\partial \text{logits}}{\partial h_2} \cdot \frac{\partial h_2}{\partial h_1} \cdot \frac{\partial h_1}{\partial W_1}
$$

### 5.2 loss.backward() 做了什么

在 PyTorch 中，反向传播被封装成一行代码：

```python
loss.backward()
```

它干了三件事：

| 步骤         | 说明                           |
| ---------- | ---------------------------- |
| 1. 构建计算图   | 前向传播时，PyTorch 自动记录每一步运算      |
| 2. 反向遍历    | 从 Loss 出发，沿计算图逆序遍历（拓扑排序）     |
| 3. 计算并存储梯度 | 用链式法则算出每个参数的梯度，存入 `.grad` 属性 |

```python
# 查看梯度
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad shape = {param.grad.shape}, mean = {param.grad.mean():.6f}")
# 输出示例：
# fc1.weight: grad shape = torch.Size([256, 784]), mean = 0.000012
# fc1.bias:   grad shape = torch.Size([256]),       mean = -0.000034
# fc2.weight: grad shape = torch.Size([128, 256]), mean = 0.000008
# ...
```

### 5.3 DNN vs CNN 反向传播对比

| 对比项 | DNN | CNN |
|--------|-----|-----|
| 反向路径 | 直线（输出层→输入层） | 有分支（卷积层滑窗共享权重） |
| 权重共享 | 无 | 有（同一个卷积核在多个位置共享） |
| 计算复杂度 | 较低 | 较高 |
| 理解难度 | 简单 | 复杂 |

> [!note] DNN 反向传播更简单
> 普通 DNN 的反向传播就是一条直线，每一层的梯度只依赖下一层传回来的误差。没有 CNN 那种"滑窗共享权重"的复杂逻辑，也没有池化层的路由问题。

---

## 第 6 步：更新参数（下山迈步）

### 6.1 梯度下降

$$
W_{new} = W_{old} - \eta \cdot \frac{\partial L}{\partial W}
$$

| 符号 | 含义 |
|------|------|
| $\eta$ | 学习率（learning rate），控制每步走多大 |
| $\frac{\partial L}{\partial W}$ | 梯度，指向 Loss 增大方向 |
| 减号 | 朝 Loss 减小方向走 |

> [!example] 类比
> 把 Loss 想象成一座山，你站在某个位置，要走到谷底（Loss 最小）。
> - 梯度告诉你"哪个方向是上坡"
> - 减号让你"朝下坡走"
> - 学习率决定你每步走多远

### 6.2 SGD vs Adam

| 优化器 | 公式核心 | 特点 | 适用场景 |
|--------|----------|------|----------|
| SGD | $W = W - \eta \cdot g$ | 简单、收敛慢 | 教学、精细调参 |
| SGD+Momentum | $v = \beta v + g$; $W = W - \eta v$ | 有惯性，减少震荡 | 大规模训练 |
| Adam | 自适应学习率 + 动量 | 收敛快、默认选择 | **大多数任务首选** |

> [!tip] 实用建议
> 新手直接用 Adam，学习率设 1e-3（`lr=0.001`），90% 的情况下都能正常工作。

### 6.3 学习率的影响

| 学习率      | 现象              |
| -------- | --------------- |
| 太大（1e-1） | Loss 震荡或爆炸（NaN） |
| 太小（1e-6） | Loss 下降极慢       |
| 合适（1e-3） | Loss 平稳下降       |

### 6.4 Iteration / Batch / Epoch

> [!important] 三个核心概念
> - **Batch（批次）**：一次喂给模型的数据量，如 64 张图
> - **Iteration（迭代）**：一次前向 + 一次反向 + 一次更新 = 1 次迭代
> - **Epoch（轮次）**：整个训练集过完一遍 = 1 个 Epoch

举例：MNIST 有 60000 张训练图，batch_size=64：
- 每个 Epoch 的迭代数 = 60000 / 64 ≈ **938 次迭代**
- 训练 10 个 Epoch = **9380 次迭代**

### 6.5 代码实现

```python
import torch.optim as optim

# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 训练循环（单个 Epoch 的核心逻辑）
model.train()  # 切换到训练模式
for batch_idx, (data, target) in enumerate(train_loader):
    data = data.view(-1, 784)       # 第1步：展平

    logits = model(data)            # 第2-3步：前向传播
    loss = criterion(logits, target) # 第4步：计算损失

    optimizer.zero_grad()           # 清空旧梯度！
    loss.backward()                 # 第5步：反向传播
    optimizer.step()                # 第6步：更新参数

    if batch_idx % 100 == 0:
        print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")
```

> [!warning] 别忘了 zero_grad()！
> PyTorch 的梯度是**累加**的。如果不清零，新梯度会叠在旧梯度上，导致参数更新方向错误。

---

## 完整 PyTorch 代码示例

以下是一个可以直接运行的完整 MNIST 训练脚本：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ========== 第1步：数据预处理 ==========
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# ========== 第2步：定义模型 ==========
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)           # 展平
        x = self.relu(self.fc1(x))     # 第1层
        x = self.relu(self.fc2(x))     # 第2层
        x = self.fc3(x)               # 输出层（不加激活）
        return x

model = MLP()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ========== 第4步：定义损失函数 ==========
criterion = nn.CrossEntropyLoss()

# ========== 第6步：定义优化器 ==========
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ========== 训练循环 ==========
epochs = 10

for epoch in range(epochs):
    # --- 训练阶段 ---
    model.train()
    train_loss = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # 第3步：前向传播
        logits = model(data)

        # 第4步：计算损失
        loss = criterion(logits, target)

        # 第5步：反向传播
        optimizer.zero_grad()
        loss.backward()

        # 第6步：更新参数
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    # --- 测试阶段 ---
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():  # 测试时不需要梯度
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            logits = model(data)
            test_loss += criterion(logits, target).item()
            pred = logits.argmax(dim=1)        # 取最大值索引作为预测
            correct += pred.eq(target).sum().item()

    avg_test_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / len(test_dataset)

    print(f"Epoch {epoch+1}/{epochs} | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Test Loss: {avg_test_loss:.4f} | "
          f"Accuracy: {accuracy:.2f}%")

print("训练完成！")
```

预期输出：

```
Epoch 1/10  | Train Loss: 0.2834 | Test Loss: 0.1523 | Accuracy: 95.32%
Epoch 2/10  | Train Loss: 0.1215 | Test Loss: 0.1102 | Accuracy: 96.61%
...
Epoch 10/10 | Train Loss: 0.0234 | Test Loss: 0.0712 | Accuracy: 97.89%
训练完成！
```

---

## 常见陷阱与解决方案

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| 忘记 `zero_grad()` | Loss 不降或乱跳 | 梯度累加 | 每次反向传播前清零 |
| 手动加 Softmax | 模型不收敛 | 双重 Softmax | 直接传 Logits 给 CrossEntropyLoss |
| 忘记展平 | 维度报错 | 输入是 4D | `x.view(-1, 784)` |
| 学习率太大 | Loss 变 NaN | 梯度爆炸 | 降低 lr，如 1e-4 |
| 没切 `model.train()` | 训练效果差 | BN/Dropout 状态错误 | 训练前 `model.train()`，测试前 `model.eval()` |
| 梯度消失 | 深层网络不学习 | Sigmoid 饱和 | 用 ReLU 替代 Sigmoid |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| 展平（Flatten） | 把多维数据拉成一维向量 |
| 线性层（Linear） | $y = Wx + b$，DNN 唯一的计算核心 |
| 激活函数 | 给网络加非线性，否则多层 = 一层 |
| ReLU | $\max(0, x)$，隐藏层默认选择 |
| Logits | 最后一层的裸分数，未归一化 |
| Softmax | 把 Logits 转成概率（和为 1） |
| 交叉熵 | 衡量预测概率分布和真实分布的差异 |
| 反向传播 | 用链式法则从 Loss 往回算每个参数的梯度 |
| 梯度下降 | $W = W - \eta \cdot g$，朝 Loss 减小方向走 |
| Epoch | 整个训练集过完一遍 |
| Batch | 一次喂给模型的数据量 |
| Iteration | 一次前向 + 一次反向 + 一次更新 |

---

## 下一步学习

- [[CNN完整流程详解]] — 对比 DNN，理解卷积如何保留空间结构
- [[Transformer完整流程详解]] — 用 Self-Attention 取代全连接，理解注意力机制
- [[ViT完整流程详解]] — 把 Transformer 用在图像上，切 Patch 当"词"
- [[反向传播详解]] — 深入链式法则的数学推导
- [[激活函数对比]] — ReLU、Sigmoid、Tanh 的详细对比
- [[优化器对比]] — SGD、Momentum、Adam 的原理与选择
- [[过拟合与正则化]] — Dropout、L2、Early Stopping
- [[PyTorch 基础]] — Tensor 操作、自动求导、nn.Module
