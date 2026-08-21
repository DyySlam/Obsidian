---
tags:
  - 深度学习
  - CNN
  - 卷积神经网络
  - 基础
  - PyTorch
created: 2026-07-22
aliases:
  - 卷积神经网络
  - ConvNet
  - CNN流程
---

# CNN 完整流程详解

> [!abstract] 概述
> 本文详细拆解 **卷积神经网络（CNN）** 从数据入口到分类输出的完整流程。以猫图分类为例，配合 PyTorch 代码和维度变化，逐步讲清卷积、池化、GAP 等每一步在做什么、为什么这么做。
>
> 与 [[MLP-DNN完整流程详解]] 形成对比：DNN 把图片"拉直"成一维向量，丢失空间结构；CNN 通过卷积核保留空间信息，逐步从"像素"抽象到"语义"。

## 流程总览

```mermaid
flowchart TD
    S0["第0步: 数据入口<br/>预处理 RGB [3,224,224]"] --> P1

    subgraph P1["阶段一: 初步粗扫"]
        S1["Conv2d(3→64, k7, s2)<br/>空间减半 224→112"] --> S2["BatchNorm + ReLU<br/>归一化 & 激活"]
        S2 --> S3["MaxPool(k3, s2)<br/>空间再减半 112→56"]
    end

    P1 --> P2

    subgraph P2["阶段二: 特征提取（重复多次）"]
        S4["Conv(stride=1)<br/>通道翻倍, 空间不变"] --> S5["Conv(stride=2)<br/>通道翻倍, 空间减半"]
        S5 --> S4B["BN + ReLU"]
        S4B --> S4
    end

    P2 --> P3

    subgraph P3["阶段三: 决策分类"]
        S6["全局平均池化 GAP<br/>[512,7,7] → [512,1,1]"] --> S7["展平 Flatten<br/>[512,1,1] → [512]"]
        S7 --> S8["全连接层<br/>Linear(512→1000)"]
        S8 --> S9["CrossEntropyLoss<br/>内部 Softmax + 交叉熵"]
    end

    S9 --> DONE["Loss 标量<br/>用于反向传播"]

    style S0 fill:#e1f5fe
    style S1 fill:#f3e5f5
    style S2 fill:#f3e5f5
    style S3 fill:#f3e5f5
    style S4 fill:#e8f5e9
    style S5 fill:#e8f5e9
    style S4B fill:#e8f5e9
    style S6 fill:#fff3e0
    style S7 fill:#fff3e0
    style S8 fill:#fff3e0
    style S9 fill:#fce4ec
    style DONE fill:#c8e6c9
```

> [!tip] CNN 的核心思想
> 随着网络加深：**空间尺寸越来越小**（从 224 到 7），**通道数越来越大**（从 3 到 512）。空间缩小 = 视野扩大，通道增多 = 特征越抽象。最终每个通道的 7x7 特征图浓缩了整张图的语义信息。

---

## 第 0 步：数据入口（预处理）

### 0.1 输入是什么？

硬盘里的一张猫图，RGB 三通道，尺寸 224x224：

$$
X \in \mathbb{R}^{3 \times 224 \times 224}
$$

| 维度 | 含义 | 数值 |
|------|------|------|
| 第 1 维 | 通道数（R, G, B） | 3 |
| 第 2 维 | 高度 | 224 |
| 第 3 维 | 宽度 | 224 |

> [!example] 生活类比
> 把 RGB 图片想象成三张叠在一起的透明胶片：红色胶片、绿色胶片、蓝色胶片。每张胶片上有 224x224 个小格子，每个格子记录一个 0~255 的亮度值。

### 0.2 归一化

一般用BatchNorm，所有Batch样本里面的“同一通道”的所有像素单独拿出来一起归一化。

$$
x_{norm} = \frac{x / 255 - \mu}{\sigma}
$$

| 步骤 | 操作 | 效果 |
|------|------|------|
| 除以 255 | $x \to x/255$ | 像素值从 [0, 255] 映射到 [0, 1] |
| 减均值 | $x - \mu$ | 均值归零 |
| 除标准差 | $x / \sigma$ | 方差归一 |

> [!warning] 为什么不直接展平？
> 这就是 CNN 和 DNN 的第一个关键区别！
>
> **DNN** 在这里会立刻 `x.view(-1, 784)` 把图片拉直成一维向量，**丢弃所有空间结构**。
>
> **CNN 不展平！** 保持 `[3, 224, 224]` 的三维形状，让卷积核去"看"空间图案。

### 0.3 代码实现

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),                    # 统一尺寸
    transforms.ToTensor(),                             # PIL → Tensor, 自动 /255
    transforms.Normalize(                              # 标准化
        mean=[0.485, 0.456, 0.406],                   # ImageNet 的 RGB 均值
        std=[0.229, 0.224, 0.225]                     # ImageNet 的 RGB 标准差
    )
])
```

> [!note] 为什么用 ImageNet 的均值和标准差？
> ImageNet 包含 120 万张图片，统计出的 RGB 均值和标准差几乎是行业默认值。即使你的数据集不是 ImageNet，用这些值也能正常工作。

---

## 阶段一：初步"粗扫"（空间减半，通道翻倍）

### 第 1 层：大核卷积（带步长）

#### 卷积是什么？

卷积核（Kernel）是一个小的权重窗口，在输入特征图上**滑动扫描**，每滑到一个位置就做一次加权求和。

$$
Y_{c,i,j} = \sum_{c'} \sum_{u} \sum_{v} K_{c,c',u,v} \cdot X_{c', i+u, j+v} + b_c
$$

| 符号 | 含义 |
|------|------|
| $K$ | 卷积核权重，形状 $(out, in, k_h, k_w)$ |
| $b$ | 偏置，形状 $(out,)$ |
| $Y$ | 输出特征图，形状 $(out, H_{out}, W_{out})$ |

#### 关键参数

```python
Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3)
```

| 参数             | 值   | 作用              |
| -------------- | --- | --------------- |
| `in_channels`  | 3   | 输入通道数（RGB）      |
| `out_channels` | 64  | 输出通道数（64 个卷积核）  |
| `kernel_size`  | 7   | 卷积核大小 7x7       |
| `stride`       | 2   | 步长 2（每隔一个像素跳一次） |
| `padding`      | 3   | 边缘填充 3 圈零       |

#### 输出尺寸计算

$$
H_{out} = \left\lfloor \frac{H_{in} + 2 \times padding - kernel}{stride} \right\rfloor + 1
$$

代入数值：

$$
H_{out} = \left\lfloor \frac{224 + 2 \times 3 - 7}{2} \right\rfloor + 1 = \left\lfloor \frac{222}{2} \right\rfloor + 1 = 111 + 1 = 112
$$

**输出形状：`[64, 112, 112]`**

> [!important] stride=2 的作用
> 步长 2 意味着卷积核每次跳 2 个像素滑动一次，所以输出空间尺寸**减半**（224 → 112）。
>


#### 通道数为什么变成 64？

`out_channels=64` 意味着这一层有 **64 个卷积核**。每个核的深度 = 输入通道数 = 3，所以每个核的形状是 `[3, 7, 7]`。

```mermaid
graph LR
    subgraph 输入["输入 [3, 224, 224]"]
        R["R 通道"]
        G["G 通道"]
        B["B 通道"]
    end

    subgraph 卷积["64 个卷积核 [3, 7, 7]"]
        K1["核 1: 找水平边缘"]
        K2["核 2: 找垂直边缘"]
        K3["核 3: 找颜色块"]
        KN["... 核 64"]
    end

    subgraph 输出["输出 [64, 112, 112]"]
        O1["特征图 1"]
        O2["特征图 2"]
        O3["特征图 3"]
        ON["... 特征图 64"]
    end

    输入 --> 卷积
    卷积 --> 输出

    style 输入 fill:#e1f5fe
    style 卷积 fill:#f3e5f5
    style 输出 fill:#e8f5e9
```

每个核在 RGB 三个通道上同时扫描 7x7 的窗口，加权求和后输出一个特征图。64 个核 = 64 张特征图。

### 第 2 层：归一化 + 激活

```python
BatchNorm2d(64)  # 对每个通道独立归一化
ReLU()           # 砍掉负数
```

#### BatchNorm（批归一化）

$$
\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad y = \gamma \hat{x} + \beta
$$

| 步骤                   | 说明                      |
| -------------------- | ----------------------- |
| 计算批次均值 $\mu_B$       | 一个 batch 内所有样本在同一通道上的均值 |
| 计算批次方差 $\sigma_B^2$  | 同上                      |
| 标准化 $\hat{x}$        | 拉回 0 均值、1 方差            |
| 缩放平移 $\gamma, \beta$ | 可学习参数，恢复表达能力            |

> [!tip] BatchNorm 的作用
> 深层网络中，每层输入的分布会不断漂移（内部协变量偏移），导致训练不稳定。BatchNorm 把分布拉回标准范围，让训练更快更稳。
>

#### ReLU 激活

$$
f(x) = \max(0, x)
$$

- 负数全部变 0（"砍掉"负数）
- 正数保持不变
- 引入非线性（没有激活函数，多层卷积 = 一层卷积）

**输出形状不变：`[64, 112, 112]`**

### 第 3 层：最大池化（暴力缩小）

```python
MaxPool2d(kernel_size=3, stride=2, padding=1)
```

#### MaxPool 是什么？

在 3x3 的窗口内取**最大值**，步长 2，空间尺寸再减半。

$$
H_{out} = \left\lfloor \frac{112 + 2 \times 1 - 3}{2} \right\rfloor + 1 = 56
$$

**输出形状：`[64, 56, 56]`**

#### 阶段一总结

```mermaid
graph LR
    A["输入<br/>[3, 224, 224]"] -->|Conv k7 s2| B["[64, 112, 112]"]
    B -->|BN + ReLU| C["[64, 112, 112]"]
    C -->|MaxPool k3 s2| D["[64, 56, 56]"]

    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#f3e5f5
    style D fill:#e8f5e9
```

| 步骤 | 操作 | 空间变化 | 通道变化 |
|------|------|----------|----------|
| 输入 | - | 224x224 | 3 |
| Conv | k7, s2 | 224→112 | 3→64 |
| BN+ReLU | - | 不变 | 不变 |
| MaxPool | k3, s2 | 112→56 | 不变 |

---

## 阶段二：特征提取（空间不变与减半交替）

### 核心模式：Conv(stride=1) + Conv(stride=2) 交替

这是 CNN 特征提取的**标准动作**。随着层数加深，空间尺寸逐步缩小，通道数逐步翻倍：

| 阶段 | 通道数 | 空间尺寸 | 说明 |
|------|--------|----------|------|
| 阶段二-1 | 64 → 128 | 56 → 56 → 28 | 先 stride=1（通道翻倍），再 stride=2（空间减半） |
| 阶段二-2 | 128 → 256 | 28 → 28 → 14 | 同上 |
| 阶段二-3 | 256 → 512 | 14 → 14 → 7 | 同上 |

### 第 4 层：卷积（通道翻倍，空间不变）

```python
Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)
```

| 参数 | 值 | 作用 |
|------|-----|------|
| `in_channels` | 64 | 输入 64 通道 |
| `out_channels` | 128 | 输出翻倍到 128 通道 |
| `kernel_size` | 3 | 小核 3x3（比第一层的 7x7 小） |
| `stride` | 1 | 步长 1，空间尺寸不变 |
| `padding` | 1 | 填充 1，保持尺寸 |

$$
H_{out} = \left\lfloor \frac{56 + 2 \times 1 - 3}{1} \right\rfloor + 1 = 56
$$

**输出形状：`[128, 56, 56]`**

> [!important] 为什么深层用 3x3 小核？
> 1. **参数更少**：3x3 核有 $9 \times in$ 个参数，7x7 核有 $49 \times in$ 个参数，差 5 倍多
> 2. **两层 3x3 的感受野 = 一层 5x5**：两层 3x3 卷积堆叠，等价于 5x5 的感受野，但参数更少、非线性更强
> 3. **更深 = 更好**：层数多了，模型表达能力更强

### 第 5 层：再次卷积（空间减半）

```python
Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)
```

$$
H_{out} = \left\lfloor \frac{56 + 2 \times 1 - 3}{2} \right\rfloor + 1 = 28
$$

**输出形状：`[256, 28, 28]`**

### 重复模式

这个 `Conv(s1) → Conv(s2) → BN → ReLU` 的模式反复执行：

```mermaid
graph TD
    A["[64, 56, 56]<br/>来自阶段一"] -->|Conv s1, 64→128| B["[128, 56, 56]<br/>通道翻倍, 空间不变"]
    B -->|Conv s2, 128→256| C["[256, 28, 28]<br/>通道翻倍, 空间减半"]
    C -->|Conv s1, 256→256| D["[256, 28, 28]<br/>通道不变, 空间不变"]
    D -->|Conv s2, 256→512| E["[512, 14, 14]<br/>通道翻倍, 空间减半"]
    E -->|Conv s1, 512→512| F["[512, 14, 14]<br/>通道不变, 空间不变"]
    F -->|Conv s2, 512→512| G["[512, 7, 7]<br/>通道不变, 空间减半"]

    style A fill:#e8f5e9
    style B fill:#f3e5f5
    style C fill:#f3e5f5
    style D fill:#f3e5f5
    style E fill:#f3e5f5
    style F fill:#f3e5f5
    style G fill:#fff3e0
```

### 感受野（Receptive Field）的概念

> [!important] 什么是感受野？
> 感受野 = 输出特征图上一个点，对应输入图像上多大的区域。
>
> 随着网络加深，感受野越来越大：
> - 第 1 层：7x7（看局部细节）
> - 中间层：覆盖大半张图（看到"猫耳朵"）
> - 最终层：7x7 的特征图，每个点感受野**覆盖全图**（理解"这是一只猫"）
>


### 阶段二结束

最终特征提取结束，数据变为 **`[512, 7, 7]`**。

此时 7x7 的特征图里，每一个点都浓缩了原始图片中一大块区域的语义信息——不再是像素值，而是高级语义特征（"猫耳朵"、"猫眼睛"、"毛发纹理"等）。

---

## 阶段三：决策分类（抛弃位置，只看综合）

### 第 6 步：全局平均池化（GAP）

```python
AdaptiveAvgPool2d(output_size=1)
```

#### 操作

对每个通道的 7x7 区域求平均值：

$$
y_c = \frac{1}{7 \times 7} \sum_{i=1}^{7} \sum_{j=1}^{7} F_{c, i, j}
$$

每个通道的 49 个数字变成 1 个平均值。

**输出形状：`[512, 1, 1]`**

#### 物理意义

> [!important] GAP 在做什么？
> 强迫模型忘记"猫耳朵在左上角还是右下角"，只保留"512 个通道各自检测到了多强的特征"。
>
> - 输入 `[512, 7, 7]`：每个通道有一个 7x7 的空间分布图（知道特征在哪）
> - 输出 `[512, 1, 1]`：每个通道只剩一个数值（只知道特征有多强，不知道在哪）
>


> [!tip] GAP vs Flatten 对比
> 在 DNN 中（[[MLP-DNN完整流程详解]]），我们用 `Flatten` 把 `[512, 7, 7]` 拉直成 `[25088]`，再接全连接层。
>
> | 方式 | 操作 | 参数量 | 过拟合风险 |
> |------|------|--------|-----------|
> | Flatten + FC | 7x7x512=25088 → FC → 1000 | 25088x1000 ≈ 2500 万 | 高 |
> | GAP + FC | 7x7→1x1=512 → FC → 1000 | 512x1000 ≈ 50 万 | 低 |
>
> GAP 把参数量减少了 50 倍，且天然具有空间不变性。

### 第 7 步：展平（Flatten）

```python
x = x.view(-1, 512)  # 或 x.flatten(1)
```

把 `[512, 1, 1]` 拉直成 `[512]` 一维向量。

> [!note] 这里才展平！
> CNN 只在**最后一步**才展平，而不是一开始就展平。这是 CNN 和 DNN 最大的区别：
> - DNN：第一步就展平 → 丢失空间信息
> - CNN：最后一步才展平 → 保留空间信息直到最后

### 第 8 步：全连接层（最终分类）

```python
Linear(in_features=512, out_features=1000)
```

$$
\text{logits} = W \cdot x + b, \quad W \in \mathbb{R}^{1000 \times 512}, \quad b \in \mathbb{R}^{1000}
$$

**输出形状：`[1000]`**（假设 ImageNet 1000 类）


### 第 9 步：损失函数（隐含 Softmax）

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)
```

与 [[MLP-DNN完整流程详解]] 完全一样：

```mermaid
flowchart LR
    Logits["Logits<br/>1000 个裸分数"] -->|Softmax| Probs["概率<br/>1000 个概率值"]
    Probs -->|取对数| LogProbs["Log 概率"]
    LogProbs -->|与标签比较| Loss["Loss<br/>标量"]

    style Logits fill:#fff3e0
    style Probs fill:#e1f5fe
    style LogProbs fill:#f3e5f5
    style Loss fill:#e8f5e9
```

> [!warning] 不要手动加 Softmax！
> `CrossEntropyLoss` 内部已集成 `LogSoftmax + NLLLoss`，直接传 Logits。这与 DNN 的规则完全一致。

---

## 完整 PyTorch 代码示例

以下是一个简化版 CNN 分类器（ResNet 风格），可直接运行：

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ========== 第0步：数据预处理 ==========
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 这里用 CIFAR-10 作为示例（10 类，比 ImageNet 快很多）
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False)

# ========== 定义 CNN 模型 ==========
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # 阶段一：初步粗扫
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 阶段二：特征提取（通道翻倍 + 空间减半）
        # Block 1: 64→128, 56→28
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Block 2: 128→256, 28→14
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.conv5 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)
        self.bn5 = nn.BatchNorm2d(256)

        # Block 3: 256→512, 14→7
        self.conv6 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(512)
        self.conv7 = nn.Conv2d(512, 512, kernel_size=3, stride=2, padding=1)
        self.bn7 = nn.BatchNorm2d(512)

        # 阶段三：决策分类
        self.gap = nn.AdaptiveAvgPool2d(1)        # 全局平均池化
        self.fc = nn.Linear(512, num_classes)      # 全连接分类

    def forward(self, x):
        # 阶段一
        x = self.relu(self.bn1(self.conv1(x)))     # [B, 64, 112, 112]
        x = self.maxpool(x)                         # [B, 64, 56, 56]

        # 阶段二
        x = self.relu(self.bn2(self.conv2(x)))      # [B, 128, 56, 56]
        x = self.relu(self.bn3(self.conv3(x)))      # [B, 128, 28, 28]

        x = self.relu(self.bn4(self.conv4(x)))      # [B, 256, 28, 28]
        x = self.relu(self.bn5(self.conv5(x)))      # [B, 256, 14, 14]

        x = self.relu(self.bn6(self.conv6(x)))      # [B, 512, 14, 14]
        x = self.relu(self.bn7(self.conv7(x)))      # [B, 512, 7, 7]

        # 阶段三
        x = self.gap(x)                              # [B, 512, 1, 1]
        x = x.view(x.size(0), -1)                   # [B, 512] 展平
        logits = self.fc(x)                          # [B, 10] 分类
        return logits

model = SimpleCNN(num_classes=10)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ========== 损失函数 + 优化器 ==========
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ========== 训练循环 ==========
epochs = 10

for epoch in range(epochs):
    # --- 训练 ---
    model.train()
    train_loss = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        logits = model(data)                         # 前向传播（不需展平！）
        loss = criterion(logits, target)             # 计算损失

        optimizer.zero_grad()
        loss.backward()                              # 反向传播
        optimizer.step()                             # 更新参数

        train_loss += loss.item()

        if batch_idx % 200 == 0:
            print(f"Epoch {epoch+1} Batch {batch_idx} Loss: {loss.item():.4f}")

    # --- 测试 ---
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            logits = model(data)
            test_loss += criterion(logits, target).item()
            pred = logits.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    avg_train = train_loss / len(train_loader)
    avg_test = test_loss / len(test_loader)
    acc = 100. * correct / len(test_dataset)

    print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train:.4f} | Test: {avg_test:.4f} | Acc: {acc:.2f}%")

print("训练完成！")
```

---

## DNN vs CNN 全面对比

| 对比维度 | DNN ([[MLP-DNN完整流程详解\|链接]]) | CNN（本文） |
|----------|------|------|
| **输入处理** | 第一步就展平为 1D 向量 | 保持 3D 形状直到最后 |
| **核心层** | Linear（全连接） | Conv2d（卷积） |
| **参数量** | 巨大（全连接，每个像素都有权重） | 少（卷积核在空间上共享权重） |
| **空间信息** | 第一步就丢失 | 逐层保留，逐步压缩 |
| **感受野** | 无（每个输入独立处理） | 逐层扩大，最终覆盖全图 |
| **平移不变性** | 无（猫在左上角和右下角是不同的输入） | 有（卷积核扫描，位置不影响结果） |
| **展平时机** | 第一步 | 最后一步（GAP 后） |
| **典型应用** | 表格数据、特征工程后的数据 | 图像、视频、空间结构数据 |

> [!tip] 一句话总结
> DNN 把图片"拍扁"了再分析；CNN 让网络"看着"图片逐步理解，从像素到边缘、从边缘到部件、从部件到整体。

---

## 维度变化速查表

| 步骤 | 操作 | 输出形状 | 空间 | 通道 |
|------|------|----------|------|------|
| 输入 | 预处理 | [3, 224, 224] | 224x224 | 3 |
| Conv1 | k7, s2 | [64, 112, 112] | 112x112 | 64 |
| MaxPool | k3, s2 | [64, 56, 56] | 56x56 | 64 |
| Conv2 | k3, s1 | [128, 56, 56] | 56x56 | 128 |
| Conv3 | k3, s2 | [128, 28, 28] | 28x28 | 128 |
| Conv4 | k3, s1 | [256, 28, 28] | 28x28 | 256 |
| Conv5 | k3, s2 | [256, 14, 14] | 14x14 | 256 |
| Conv6 | k3, s1 | [512, 14, 14] | 14x14 | 512 |
| Conv7 | k3, s2 | [512, 7, 7] | 7x7 | 512 |
| GAP | AvgPool | [512, 1, 1] | 1x1 | 512 |
| Flatten | view | [512] | - | - |
| FC | Linear | [1000] | - | - |

> [!important] 空间缩小，通道增多的规律
> 空间从 224 → 112 → 56 → 28 → 14 → 7，每次减半。
> 通道从 3 → 64 → 128 → 256 → 512，每次翻倍。
> 这不是巧合，而是 CNN 的设计哲学：**用空间分辨率换取通道深度（语义抽象度）**。

---

## 常见陷阱与解决方案

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| 手动展平输入 | 丢失空间信息 | 用了 DNN 的做法 | 保持 `[B, C, H, W]` 四维形状 |
| 忘记 BatchNorm | 训练不稳定 | 内部协变量偏移 | 每个 Conv 后面加 BN |
| 卷积后维度报错 | 维度不匹配 | padding/stride 计算错误 | 用公式验证 $H_{out}$ |
| 没有 GAP 直接 Flatten | 参数爆炸 | 512x7x7=25088 维全连接 | 先 GAP 再 FC |
| 训练时没 `model.train()` | BN 用了测试统计量 | 模式未切换 | 训练前 `train()`，测试前 `eval()` |
| 忘记 `zero_grad()` | Loss 不降 | 梯度累加 | 每次反向传播前清零 |
| 手动加 Softmax | 不收敛 | 双重 Softmax | 直接传 Logits 给 CrossEntropyLoss |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| 卷积核（Kernel） | 在输入上滑动的小权重窗口，提取局部特征 |
| 步长（Stride） | 卷积核每次滑动的距离，stride=2 让空间减半 |
| 填充（Padding） | 边缘补零，控制输出尺寸 |
| 通道（Channel） | 特征图的数量，通道越多 = 检测的特征种类越多 |
| 感受野（Receptive Field） | 输出上一个点对应输入上多大的区域 |
| BatchNorm | 批归一化，稳定训练 |
| MaxPool | 取窗口最大值，缩小空间 |
| GAP | 全局平均池化，抛弃位置只保留强度 |
| 展平时机 | CNN 在最后一步才展平（GAP 后），DNN 在第一步就展平 |
| 权重共享 | 同一个卷积核在所有位置共享权重，大幅减少参数 |

---

## 下一步学习

- [[MLP-DNN完整流程详解]] — 对比 DNN，理解为什么要保留空间结构
- [[Transformer完整流程详解]] — 抛弃卷积，用 Self-Attention 建模全局关系
- [[ViT完整流程详解]] — CNN vs ViT：卷积 vs 注意力，谁更适合图像
- [[卷积计算详解]] — 深入卷积运算的数学推导
- [[BatchNorm 详解]] — 批归一化的原理与实现
- [[感受野计算]] — 如何计算每一层的感受野
- [[ResNet 详解]] — 残差连接如何解决深层网络退化
- [[优化器对比]] — SGD、Momentum、Adam 的原理与选择
- [[过拟合与正则化]] — Dropout、L2、Early Stopping
