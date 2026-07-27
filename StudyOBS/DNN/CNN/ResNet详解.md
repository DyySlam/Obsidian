---
tags:
  - 深度学习
  - CNN
  - ResNet
  - 残差连接
  - PyTorch
created: 2026-07-22
aliases:
  - 残差网络
  - Residual Network
  - 残差连接
  - Skip Connection
---

# ResNet 详解

> [!abstract] 概述
> **ResNet（Residual Network，残差网络）** 由何恺明等人于 2015 年提出，是深度学习史上最具影响力的架构之一。它通过引入**残差连接（Residual Connection / Skip Connection）**，成功训练了深达 152 层（甚至上千层）的网络，一举解决了"网络越深反而越差"的退化问题，在 ImageNet 上将 top-5 错误率降到 3.57%，远超人类水平。
>
> 残差连接的核心思想极其简单：在网络块中加入一条"捷径"，让输入可以**直接跳过若干层**与输出相加。这个看似微小的改动，却彻底改变了深度网络的可训练性，成为之后几乎所有现代深度网络（DenseNet、Transformer、ViT 等）的标配组件。
>
> 本文将从退化问题出发，逐步推导残差连接的数学原理，对比 BasicBlock 与 Bottleneck 两种残差块，详解 ResNet-50 的逐层结构，并给出完整的 PyTorch 实现。建议结合 [[CNN完整流程详解]] 一起阅读，理解 ResNet 是如何在标准 CNN 基础上"加一条线"就解决大问题的。
>
> **一句话总结**：残差连接 = 运镜小车传输视频时，除了经过处理器（子层），还有一条直通线（shortcut），原始信号直接到达，确保即使层数再多，信号也不会彻底丢失。

---

## 1. 深层网络的退化问题

### 1.1 直觉：更深应该更好？

在 ResNet 之前，普遍的共识是"**网络越深，表达能力越强**"。直觉上，一个更深的网络至少可以退化成浅层网络——只要把多出来的层学成恒等映射（identity mapping，输入什么就输出什么），效果就不会比浅层差。

$$
\text{更深的网络} \geq \text{浅层网络} \quad (\text{理论上})
$$

然而实验结果却给出了相反的结论。

### 1.2 实验现象：56 层反而比 20 层差

何恺明等人在论文中用 Plain Network（普通堆叠卷积网络，不加残差）做了对比实验：在 CIFAR-10 数据集上，**56 层网络的训练误差和测试误差都比 20 层网络更高**。

> [!warning] 这是退化问题，不是过拟合！
> 关键点在于：**训练误差也在升高**。如果是过拟合，应该是训练误差低、测试误差高（模型记住了训练集但泛化差）。而这里的退化是连训练集都拟合不好，说明优化本身出了问题——深层网络根本学不到（或学不会）恒等映射。
>
> **类比理解**：把运镜小车想象成信号传输系统。小车层数太多后，视频信号层层传递、层层处理，**信号层层传递后失真**，最终到达的画面反而模糊。小车不是"想偷懒"（过拟合），而是"传不动了"（优化困难）。

```mermaid
flowchart LR
    subgraph 退化问题["退化问题（CIFAR-10）"]
        direction TB
        A["训练开始"] --> B{"网络深度?"}
        B -->|"20 层"| C["信号传输顺畅<br/>训练误差低"]
        B -->|"56 层"| D["信号层层失真<br/>训练误差反而更高"]
        C --> E["测试误差 ≈ 训练误差"]
        D --> F["测试误差 ≈ 训练误差<br/>（不是过拟合！）"]
    end

    style C fill:#c8e6c9
    style D fill:#ffcdd2
    style F fill:#ffcdd2
    style E fill:#c8e6c9
```

### 1.3 误差对比曲线

下图展示 Plain Network 中 20 层与 56 层在训练和测试过程中的误差变化。可以清楚看到：**无论训练还是测试，56 层始终高于 20 层**，且差距随训练进行并没有缩小。

```mermaid
flowchart TD
    subgraph 训练误差["训练误差（越低越好）"]
        direction LR
        T1["迭代次数 →"] --> T2["20层: 较低<br/>56层: 明显更高"]
    end
    subgraph 测试误差["测试误差（越低越好）"]
        direction LR
        Te1["迭代次数 →"] --> Te2["20层: 较低<br/>56层: 明显更高"]
    end
    训练误差 --> 结论["结论: 56层在训练集和测试集上都更差<br/>= 退化问题（非过拟合）<br/>= 优化困难，学不到恒等映射"]

    style T2 fill:#c8e6c9
    style Te2 fill:#c8e6c9
    style 结论 fill:#fff3e0
```

> [!tip] 为什么深层网络学不到恒等映射？
> 理论上一个非线性层可以近似恒等映射，但用随机初始化的权重 + ReLU + BN 组合，**梯度要让这一层精确收敛到"什么都不做"非常困难**。优化器在没有引导的情况下，更倾向于学到一些非平凡的变换，而这些变换叠加起来反而破坏了已有特征。残差连接正是给了网络一个"显式的恒等映射起点"。

### 1.4 退化的根因

退化问题**不是梯度消失**（虽然深层网络也有梯度消失问题，但 BN 已经部分缓解）。真正的根因是：

| 根因 | 说明 |
|------|------|
| 恒等映射难学 | 优化器很难把一堆非线性层精确调到"恒等"，多出来的层反而引入噪声 |
| 优化 landscape 恶化 | 深度堆叠使损失曲面变得崎岖，梯度方向混乱，陷入不好的局部解 |
| 信号路径过长 | 前向信息和反向梯度都要穿过很多层，层层衰减/失真 |

> [!info] 类比：运镜小车信号失真
> 运镜小车把拍摄到的视频回传给控制中心。每经过一个中继处理器（网络层），信号都会被重新编码、压缩。层数（中继）越多，**信号层层传递后失真**越严重。即使每个中继"理论上"可以原样转发，实际却做不到无损。
>
> 解决办法不是减少中继，而是**给信号加一条直通线**——这就是残差连接。

---

## 2. 残差连接的核心思想

### 2.1 问题转化：从学 H(x) 到学 F(x)

假设我们希望一个网络块（由若干层组成）学习一个潜在的映射 $H(x)$，把输入 $x$ 变成期望的输出。

- **传统网络**：直接让这堆层去拟合 $H(x)$。
- **残差网络**：让这堆层去拟合**残差** $F(x) = H(x) - x$，最终输出为 $H(x) = F(x) + x$。

$$
\boxed{H(x) = F(x) + x \quad \Longleftrightarrow \quad F(x) = H(x) - x}
$$

### 2.2 为什么学残差更容易？

> [!example] 类比：学残差 = 学"微调"而非"从头走"
> 运镜小车要从 A 点走到 B 点。
> - **传统网络**：让小车从头学"怎么走完整条路线"——需要学的位移很大、很复杂。
> - **残差网络**：先假设小车"直走"（恒等映射 $x$，相当于 baseline），然后只学"在直走的基础上怎么微调"（残差 $F(x)$，相当于偏移量）。
>
> 学一个小的偏移量（残差）远比学一个完整的大变换容易。当最优解恰好是恒等映射时，网络只需把 $F(x)$ 学成 0 即可——把权重推近 0 比精确构造恒等映射简单得多。

### 2.3 残差块结构

一个基本的残差块包含两条路径：

1. **主路径（main path）**：经过若干卷积层（+ BN + ReLU），拟合 $F(x)$
2. **捷径（shortcut / skip connection）**：直接把输入 $x$ 加到主路径输出上

```mermaid
flowchart LR
    X["输入 x<br/>[C, H, W]"] --> MAIN
    X --> SHORT["shortcut<br/>恒等 / 1x1 conv"]
    subgraph MAIN["主路径 F(x)"]
        M1["Conv 3x3<br/>+ BN + ReLU"] --> M2["Conv 3x3<br/>+ BN"]
    end
    MAIN --> ADD(("+"))
    SHORT --> ADD
    ADD --> RELU["ReLU"]
    RELU --> Y["输出 y = F(x) + x<br/>[C, H, W]"]

    style X fill:#e1f5fe
    style Y fill:#c8e6c9
    style SHORT fill:#fff3e0
    style ADD fill:#fce4ec
    style MAIN fill:#f3e5f5
```

> [!tip] shortcut 上的 + 操作
> 这里的 `+` 是**逐元素相加（element-wise add）**，要求主路径输出和 shortcut 输出的形状完全一致 `[C, H, W]`。如果两者形状不一致（如下采样时通道翻倍、空间减半），shortcut 上需要加一个 1x1 卷积（带 stride）来对齐形状——见第 4 节和第 9 节的陷阱。

### 2.4 残差连接 = 直通线

> [!info] 类比：运镜小车的直通线
> 运镜小车传输视频时，视频信号有两条路径到达控制中心：
> - **主路径**：经过一堆处理器（子层），做增强、压缩、识别等复杂处理（拟合 $F(x)$）
> - **直通线（shortcut）**：原始信号不经过任何处理，直接到达
>
> 最终控制中心收到的是 `处理后的信号 + 原始信号`。即使处理器把信号搞砸了，原始信号也还在，至少不会比"什么都不处理"更差。这条直通线就是残差连接。

---

## 3. 为什么残差能解决梯度消失

残差连接不仅解决前向信号失真，更关键的是**彻底改变了反向梯度的传播路径**。下面从数学角度推导。

### 3.1 传统网络的梯度链

对于一个 $L$ 层的传统网络，第 $l$ 层的输出为 $x_l = \mathcal{F}(x_{l-1}, W_l)$，损失为 $\mathcal{L}$。由链式法则：

$$
\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \cdot \prod_{i=l+1}^{L} \frac{\partial x_i}{\partial x_{i-1}}
$$

问题在于连乘项 $\prod \frac{\partial x_i}{\partial x_{i-1}}$：当每项都略小于 1 时，乘积**指数级衰减**（梯度消失）；当略大于 1 时，**指数级爆炸**。层数 $L$ 越大，问题越严重。

### 3.2 残差网络的梯度推导

残差块的前向传播为：

$$
x_{l+1} = x_l + F(x_l, W_l)
$$

对 $x_l$ 求偏导（链式法则，注意 $x_l$ 同时出现在 $F$ 内部和 shortcut 上）：

$$
\frac{\partial x_{l+1}}{\partial x_l} = \underbrace{\frac{\partial F(x_l, W_l)}{\partial x_l}}_{\text{主路径梯度}} + \underbrace{1}_{\text{shortcut 梯度}}
$$

于是从第 $l$ 层到第 $L$ 层的梯度为：

$$
\boxed{
\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left( 1 + \frac{\partial}{\partial x_l} \sum_{i=l}^{L-1} F(x_i, W_i) \right)
}
$$

### 3.3 关键结论：梯度可以走 shortcut 直接回传

| 对比项 | 传统网络 | 残差网络 |
|--------|----------|----------|
| 梯度形式 | $\prod \frac{\partial x_i}{\partial x_{i-1}}$（连乘，易消失/爆炸） | $1 + \text{某项}$（加法，有保底） |
| 极端情况 | 若某层梯度→0，整个连乘→0，前面层学不动 | 即使 $\frac{\partial F}{\partial x_l} \to 0$，仍有 `+1` 项，梯度至少为 $\frac{\partial \mathcal{L}}{\partial x_L}$ |
| 信号回传 | 必须穿过每一层 | 可以走 shortcut 直接回传，跳过中间所有层 |

> [!important] "+1" 的意义
> 公式中的 `+1` 来自 shortcut 的恒等映射。它保证了：**即使主路径 $F$ 的梯度完全消失，梯度仍然能通过 shortcut 以 1 的系数无损回传到任意浅层**。这就是为什么残差网络可以训练到上百层甚至上千层而梯度不消失。
>
> 类比：运镜小车的控制指令从中心下发给各个中继。传统网络只能层层转发，某一层断了整条链就断了；残差网络有一条直通线，指令可以直接到达任意一层，不会因为中间层失效而丢失。

```mermaid
flowchart LR
    L["Loss"] -.->|反向梯度| B3["残差块3"]
    B3 -.-> B2["残差块2"]
    B2 -.-> B1["残差块1"]

    B3 -.->|"shortcut<br/>梯度=1 直达"| B1

    style B1 fill:#c8e6c9
    style B2 fill:#fff3e0
    style B3 fill:#fff3e0
    style L fill:#fce4ec
```

---

## 4. BasicBlock vs Bottleneck

ResNet 中有两种残差块设计。浅层网络（ResNet-18/34）用 **BasicBlock**，深层网络（ResNet-50/101/152）用 **Bottleneck**。

### 4.1 BasicBlock（两层 3x3）

结构：`Conv3x3 → BN → ReLU → Conv3x3 → BN → (+shortcut) → ReLU`

```mermaid
flowchart TD
    X1["输入 x<br/>[C, H, W]"] --> C1["Conv 3x3, stride=s<br/>[C, H/s, W/s]"]
    C1 --> BN1["BN"]
    BN1 --> R1["ReLU"]
    R1 --> C2["Conv 3x3, stride=1<br/>[C, H/s, W/s]"]
    C2 --> BN2["BN"]
    X1 --> S1["shortcut<br/>identity / 1x1 conv"]
    BN2 --> A1(("+"))
    S1 --> A1
    A1 --> R2["ReLU"]
    R2 --> Y1["输出<br/>[C, H/s, W/s]"]

    style X1 fill:#e1f5fe
    style Y1 fill:#c8e6c9
    style S1 fill:#fff3e0
    style A1 fill:#fce4ec
```

### 4.2 Bottleneck（1x1 → 3x3 → 1x1）

结构：`Conv1x1(降维) → BN → ReLU → Conv3x3 → BN → ReLU → Conv1x1(升维) → BN → (+shortcut) → ReLU`

```mermaid
flowchart TD
    X2["输入 x<br/>[4C, H, W]"] --> D1["Conv 1x1, 降维<br/>[C, H, W]"]
    D1 --> BN3["BN"]
    BN3 --> R3["ReLU"]
    R3 --> C3["Conv 3x3, stride=s<br/>[C, H/s, W/s]"]
    C3 --> BN4["BN"]
    BN4 --> R4["ReLU"]
    R4 --> U1["Conv 1x1, 升维<br/>[4C, H/s, W/s]"]
    U1 --> BN5["BN"]
    X2 --> S2["shortcut<br/>identity / 1x1 conv"]
    BN5 --> A2(("+"))
    S2 --> A2
    A2 --> R5["ReLU"]
    R5 --> Y2["输出<br/>[4C, H/s, W/s]"]

    style X2 fill:#e1f5fe
    style Y2 fill:#c8e6c9
    style S2 fill:#fff3e0
    style A2 fill:#fce4ec
    style D1 fill:#e8f5e9
    style U1 fill:#e8f5e9
```

### 4.3 对比表格

| 特性 | BasicBlock | Bottleneck |
|------|-----------|------------|
| 卷积层数 | 2 层 | 3 层 |
| 卷积序列 | 3x3 → 3x3 | 1x1 → 3x3 → 1x1 |
| 通道变化 | 不变（C → C） | 先降维 4C→C，再升维 C→4C |
| 3x3 卷积作用域 | 在原通道数上做空间卷积 | 在压缩后的低通道上做空间卷积 |
| 参数量（C=256） | 2 × 256 × 256 × 9 ≈ 1.18M | 1×1: 4×256×256 + 3×3: 256×256×9 + 1×1: 256×1024 ≈ 1.05M |
| 计算量 | 较高（3x3 在高通道上算） | 较低（3x3 在低通道上算） |
| 使用网络 | ResNet-18 / 34 | ResNet-50 / 101 / 152 |
| 设计动机 | 简单直接，适合浅层 | 深层网络用 1x1 降维减少 3x3 计算量，在同样深度下省算力 |

> [!note] 为什么深层网络用 Bottleneck？
> 深层网络层数多，如果每层都用 BasicBlock（两层 3x3 在高通道上做卷积），计算量会爆炸。Bottleneck 用 1x1 卷积先把通道从 4C 压到 C，3x3 卷积在低通道上做空间特征提取，再用 1x1 升回 4C。这样 3x3 的计算量降到原来的 1/4，整体更高效。代价是多了两个 1x1 卷积，但 1x1 计算很便宜。

### 4.4 通道比例约定

> [!warning] Bottleneck 的 4x 通道扩展
> Bottleneck 块中，输入/输出通道数是 3x3 卷积通道数的 **4 倍**（即 expansion = 4）。例如 ResNet-50 第一个 Bottleneck：输入 256 通道 → 1x1 降到 64 → 3x3 在 64 上算 → 1x1 升回 256。BasicBlock 的 expansion = 1（输入输出通道相同）。这个 `expansion` 系数在 PyTorch 实现中非常重要。

---

## 5. ResNet 各版本结构

ResNet 家族包含多个深度版本，区别在于**堆叠的残差块数量不同**。所有版本共享相同的前缀（conv1 + maxpool）和后缀（GAP + FC），中间由 4 个 stage 组成。

### 5.1 整体结构

```
输入 [3, 224, 224]
  → conv1: 7x7, s2, 64  →  [64, 112, 112]
  → maxpool: 3x3, s2     →  [64, 56, 56]
  → conv2_x (stage 1)    →  [64 or 256, 56, 56]
  → conv3_x (stage 2)    →  [128 or 512, 28, 28]
  → conv4_x (stage 3)    →  [256 or 1024, 14, 14]
  → conv5_x (stage 4)    →  [512 or 2048, 7, 7]
  → GAP                  →  [512 or 2048, 1, 1]
  → FC                   →  [1000]
```

### 5.2 各版本层配置

| 网络名 | conv1 | conv2_x | conv3_x | conv4_x | conv5_x | 总层数 | 块类型 |
|--------|-------|---------|---------|---------|---------|--------|--------|
| ResNet-18 | 7x7,64 | 2 × B | 2 × B | 2 × B | 2 × B | 18 | BasicBlock |
| ResNet-34 | 7x7,64 | 3 × B | 4 × B | 6 × B | 3 × B | 34 | BasicBlock |
| ResNet-50 | 7x7,64 | 3 × Bott | 4 × Bott | 6 × Bott | 3 × Bott | 50 | Bottleneck |
| ResNet-101 | 7x7,64 | 3 × Bott | 4 × Bott | 23 × Bott | 3 × Bott | 101 | Bottleneck |
| ResNet-152 | 7x7,64 | 3 × Bott | 8 × Bott | 36 × Bott | 3 × Bott | 152 | Bottleneck |

> B = BasicBlock（算 2 层），Bott = Bottleneck（算 3 层）。层数计算：conv1 算 1 层，每个 stage 的块数 × 每块卷积层数 + 最后的 FC 算 1 层。
>
> 例如 ResNet-50：1 + (3+4+6+3)×3 + 1 = 1 + 48 + 1 = 50。

### 5.3 各 stage 的通道数

| stage | 输出空间 | BasicBlock 通道 | Bottleneck 通道（3x3 / 输出） |
|-------|----------|-----------------|------------------------------|
| conv2_x | 56 × 56 | 64 | 64 / 256 |
| conv3_x | 28 × 28 | 128 | 128 / 512 |
| conv4_x | 14 × 14 | 256 | 256 / 1024 |
| conv5_x | 7 × 7 | 512 | 512 / 2048 |

每个 stage 的**第一个块**负责下采样（stride=2，空间减半，通道翻倍），其余块 stride=1（空间和通道不变）。conv2_x 的第一个块虽然通道从 64（conv1 输出）变到 256（Bottleneck），但空间不变（stride=1）。

---

## 6. ResNet-50 完整结构详解

以 ResNet-50 为例，逐层追踪张量维度的变化。这与 [[CNN完整流程详解]] 中的维度追踪方法一致，只是中间换成了 Bottleneck 残差块。

### 6.1 前缀：conv1 + maxpool

| 层 | 操作 | kernel | stride | padding | 输入形状 | 输出形状 |
|----|------|--------|--------|---------|----------|----------|
| conv1 | Conv + BN + ReLU | 7×7 | 2 | 3 | [3, 224, 224] | [64, 112, 112] |
| maxpool | MaxPool | 3×3 | 2 | 1 | [64, 112, 112] | [64, 56, 56] |

### 6.2 conv2_x（3 个 Bottleneck，空间 56）

| 块 | 操作 | 输入形状 | 输出形状 | shortcut |
|----|------|----------|----------|----------|
| 块1 | 1x1(256→64) → 3x3(64→64,s1) → 1x1(64→256) | [256, 56, 56] | [256, 56, 56] | 1x1 conv（64→256）|
| 块2 | 1x1(256→64) → 3x3(64→64,s1) → 1x1(64→256) | [256, 56, 56] | [256, 56, 56] | identity |
| 块3 | 1x1(256→64) → 3x3(64→64,s1) → 1x1(64→256) | [256, 56, 56] | [256, 56, 56] | identity |

> [!note] conv2_x 块1 的输入其实是 [64, 56, 56]（来自 maxpool），第一个 1x1 把它升到 64，3x3 在 64 上算，最后 1x1 升到 256。shortcut 用 1x1 conv 把 [64,56,56] → [256,56,56] 对齐。为统一表示，上表写成 256 输入。实际实现中 conv2_x 第一个块的 in_channels=64。

### 6.3 conv3_x（4 个 Bottleneck，空间 56→28）

| 块 | 操作 | 输入形状 | 输出形状 | shortcut |
|----|------|----------|----------|----------|
| 块1 | 1x1(256→128) → 3x3(128→128,s2) → 1x1(128→512) | [256, 56, 56] | [512, 28, 28] | 1x1 conv, s2（256→512）|
| 块2 | 1x1(512→128) → 3x3(128→128,s1) → 1x1(128→512) | [512, 28, 28] | [512, 28, 28] | identity |
| 块3 | 同块2 | [512, 28, 28] | [512, 28, 28] | identity |
| 块4 | 同块2 | [512, 28, 28] | [512, 28, 28] | identity |

### 6.4 conv4_x（6 个 Bottleneck，空间 28→14）

| 块 | 操作 | 输入形状 | 输出形状 | shortcut |
|----|------|----------|----------|----------|
| 块1 | 1x1(512→256) → 3x3(256→256,s2) → 1x1(256→1024) | [512, 28, 28] | [1024, 14, 14] | 1x1 conv, s2（512→1024）|
| 块2~6 | 1x1(1024→256) → 3x3(256→256,s1) → 1x1(256→1024) | [1024, 14, 14] | [1024, 14, 14] | identity |

### 6.5 conv5_x（3 个 Bottleneck，空间 14→7）

| 块 | 操作 | 输入形状 | 输出形状 | shortcut |
|----|------|----------|----------|----------|
| 块1 | 1x1(1024→512) → 3x3(512→512,s2) → 1x1(512→2048) | [1024, 14, 14] | [2048, 7, 7] | 1x1 conv, s2（1024→2048）|
| 块2 | 1x1(2048→512) → 3x3(512→512,s1) → 1x1(512→2048) | [2048, 7, 7] | [2048, 7, 7] | identity |
| 块3 | 同块2 | [2048, 7, 7] | [2048, 7, 7] | identity |

### 6.6 后缀：GAP + FC

| 层 | 操作 | 输入形状 | 输出形状 |
|----|------|----------|----------|
| GAP | AdaptiveAvgPool2d(1) | [2048, 7, 7] | [2048, 1, 1] |
| Flatten | view | [2048, 1, 1] | [2048] |
| FC | Linear(2048, 1000) | [2048] | [1000] |

### 6.7 维度变化总览

```mermaid
flowchart TD
    IN["输入 [3, 224, 224]"] --> C1["conv1 [64, 112, 112]"]
    C1 --> MP["maxpool [64, 56, 56]"]
    MP --> S1["conv2_x [256, 56, 56]"]
    S1 --> S2["conv3_x [512, 28, 28]"]
    S2 --> S3["conv4_x [1024, 14, 14]"]
    S3 --> S4["conv5_x [2048, 7, 7]"]
    S4 --> GAP["GAP [2048, 1, 1]"]
    GAP --> FC["FC [1000]"]

    style IN fill:#e1f5fe
    style FC fill:#c8e6c9
    style S1 fill:#f3e5f5
    style S2 fill:#f3e5f5
    style S3 fill:#f3e5f5
    style S4 fill:#f3e5f5
```

> [!tip] 与 [[CNN完整流程详解]] 的对应
> ResNet-50 的整体流程（conv → pool → 多 stage 特征提取 → GAP → FC）与标准 CNN 完全一致，区别仅在于：每个 stage 内部把"普通卷积层堆叠"换成了"带 shortcut 的 Bottleneck 块堆叠"。可以说 ResNet 就是给 CNN 的每个特征提取块加了一条直通线。

---

## 7. 残差连接的变体

残差连接的成功启发了大量后续工作。下面介绍几种重要的变体和扩展。

### 7.1 Pre-activation ResNet（ResNet v2）

何恺明等人在后续工作中调整了 BN/ReLU 的位置，提出 **pre-activation** 结构。

**原始（post-activation）**：`Conv → BN → ReLU → Conv → BN → (+x) → ReLU`
**Pre-activation**：`BN → ReLU → Conv → BN → ReLU → Conv → (+x)`

```mermaid
flowchart LR
    subgraph 原始["Post-activation"]
        P1["x"] --> P2["Conv→BN→ReLU"]
        P2 --> P3["Conv→BN"]
        P3 --> P4["+x"]
        P4 --> P5["ReLU"]
    end
    subgraph 预激活["Pre-activation"]
        Q1["x"] --> Q2["BN→ReLU→Conv"]
        Q2 --> Q3["BN→ReLU→Conv"]
        Q3 --> Q4["+x"]
    end
```

| 对比 | Post-activation | Pre-activation |
|------|-----------------|----------------|
| BN/ReLU 位置 | 卷积后 | 卷积前 |
| shortcut 是否纯净 | shortcut 后还有 ReLU，不是严格恒等 | shortcut 是严格恒等，梯度回传更干净 |
| 训练极深网络 | 200+ 层开始困难 | 可训练上千层 |
| 设计哲学 | 先变换再激活 | 先归一化再变换 |

> [!important] 为什么 pre-activation 更好？
> 在 post-activation 中，shortcut 相加后还要过一个 ReLU，这意味着 shortcut 并非严格恒等（ReLU 会截断负值），梯度回传仍受影响。Pre-activation 让 shortcut 直接相连，实现"理论上的纯恒等映射"，梯度可以从 loss 无损直达任意层，因此能训练更深的网络。

### 7.2 DenseNet 的密集连接

DenseNet（Huang et al., 2017）把残差连接推向极致：**不是相加，而是拼接（concatenation）**，并且每一层都和前面所有层相连。

- ResNet：$x_l = x_{l-1} + F(x_{l-1})$ （元素相加）
- DenseNet：$x_l = [x_0, x_1, \dots, x_{l-1}, F(x_{l-1})]$ （通道拼接）

```mermaid
flowchart LR
    X0["x0"] --> F1["F1"]
    X0 --> C1["concat"]
    F1 --> X1["x1"]
    X1 --> F2["F2"]
    X1 --> C2["concat"]
    X0 --> C2
    F2 --> X2["x2"]
    X2 --> F3["F3"]
    X0 --> C3["concat"]
    X1 --> C3
    X2 --> C3
    F3 --> X3["x3"]

    style C1 fill:#fff3e0
    style C2 fill:#fff3e0
    style C3 fill:#fff3e0
```

| 特性 | ResNet | DenseNet |
|------|--------|----------|
| 连接方式 | 相加 | 拼接 |
| 特征复用 | 隐式（相加会覆盖） | 显式（所有历史特征都保留） |
| 通道增长 | 固定 | 持续增长（需用 transition 层压缩） |
| 参数效率 | 一般 | 更高（每层窄，靠复用） |

### 7.3 Highway Network

Highway Network（Srivastava et al., 2015）比 ResNet 稍早提出，引入了**门控机制**：

$$
y = T(x) \cdot H(x) + (1 - T(x)) \cdot x
$$

其中 $T(x) \in [0,1]$ 是一个学习到的门控函数，决定多少比例走主路径、多少走 shortcut。

| 特性 | ResNet | Highway Network |
|------|--------|-----------------|
| shortcut 权重 | 固定为 1 | 学习得到的门控 $T(x)$ |
| 参数量 | shortcut 无参数 | 门控有额外参数 |
| 极深训练 | 有效 | 有效但更复杂 |
| 流行度 | 广泛采用 | 较少使用（被 ResNet 简化版取代）|

> [!tip] ResNet 是 Highway 的特例
> 当 Highway 的门控 $T(x) \equiv 1$ 时，$y = H(x)$，退化为普通网络；当 $T(x) \equiv 0$ 时，$y = x$，纯恒等。ResNet 相当于固定 $T(x)$ 使主路径和 shortcut 各贡献一半（通过相加），去掉了门控参数，更简洁也更有效。

### 7.4 其他扩展

| 变体 | 核心改动 | 特点 |
|------|----------|------|
| ResNeXt | 引入分组卷积（grouped conv），多分支相加 | 在同等参数下精度更高 |
| Wide ResNet | 加宽通道而非加深 | 浅而宽，训练更快 |
| Stochastic Depth | 训练时随机丢弃某些残差块（只用 shortcut） | 正则化，加速训练 |
| SE-ResNet | 在残差块后加 Squeeze-and-Excitation 通道注意力 | 通道加权，精度提升 |

---

## 8. PyTorch 代码实现

下面给出完整的 ResNet 实现，包含 BasicBlock、Bottleneck 和 ResNet 主类，支持构造 ResNet-18/34/50/101/152。代码风格参考 `torchvision.models.resnet`。

### 8.1 基础组件

```python
import torch
import torch.nn as nn


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 卷积，不偏置（因为后面跟 BN）"""
    return nn.Conv2d(
        in_planes, out_planes,
        kernel_size=3, stride=stride,
        padding=1, bias=False
    )


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 卷积，用于降维/升维和 shortcut 对齐"""
    return nn.Conv2d(
        in_planes, out_planes,
        kernel_size=1, stride=stride,
        bias=False
    )
```

> [!note] 为什么 Conv 不用 bias？
> 因为后面紧跟 BatchNorm 层，BN 本身有偏移参数 $\beta$，Conv 的 bias 会被 BN 的归一化抵消，属于冗余参数。去掉 bias 可节省参数和计算。详见 [[BatchNorm详解]]。

### 8.2 BasicBlock

```python
class BasicBlock(nn.Module):
    expansion = 1  # 输出通道数 = planes * expansion

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        """
        inplanes:  输入通道数
        planes:    中间通道数（输出 = planes * expansion）
        stride:    第一个卷积的步长（用于下采样）
        downsample: shortcut 路径（当 inplanes != planes*expansion 时需要）
        """
        super().__init__()
        # 主路径：两层 3x3
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        # shortcut 路径（None 表示恒等）
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x  # 保存输入用于 shortcut

        out = self.conv1(x)   # [C_in, H, W] -> [planes, H/s, W/s]
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out) # [planes, H/s, W/s] -> [planes, H/s, W/s]
        out = self.bn2(out)

        # 如果需要下采样/对齐通道，shortcut 经过 downsample
        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity  # 残差相加
        out = self.relu(out)  # 相加后再激活
        return out
```

### 8.3 Bottleneck

```python
class Bottleneck(nn.Module):
    expansion = 4  # 输出通道数 = planes * 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        width = planes  # 3x3 卷积的通道数（已被 1x1 压缩）
        # 主路径：1x1 降维 -> 3x3 空间 -> 1x1 升维
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)  # 只在 3x3 上做下采样
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)  # 升维到 4 倍
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)   # 1x1 降维
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out) # 3x3 空间卷积（可能 stride=2 下采样）
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out) # 1x1 升维
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity  # 残差相加
        out = self.relu(out)
        return out
```

> [!important] 下采样只在 3x3 上做
> Bottleneck 中，stride=2 的下采样放在**第二个卷积（3x3）**上，而不是第一个 1x1。这是为了在低通道（已降维）上做下采样，减少计算量。如果放在 1x1 上，会在高通道上做下采样，浪费算力。

### 8.4 ResNet 主类

```python
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):
        """
        block:  BasicBlock 或 Bottleneck
        layers: 各 stage 的块数，如 [3, 4, 6, 3] 对应 ResNet-50
        """
        super().__init__()
        self.inplanes = 64

        # 前缀：conv1 + bn + relu + maxpool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 个 stage
        self.layer1 = self._make_layer(block, 64,  layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 后缀：GAP + FC
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        """构建一个 stage（多个残差块堆叠）"""
        downsample = None
        # 第一个块需要 downsample 的情况：
        #   1. stride != 1（空间下采样）
        #   2. 输入通道 != 输出通道（通道变化）
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        # 第一个块：可能下采样，传入 downsample
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion  # 更新输入通道
        # 其余块：stride=1，无 downsample
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 前缀
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 4 个 stage
        x = self.layer1(x)  # conv2_x
        x = self.layer2(x)  # conv3_x
        x = self.layer3(x)  # conv4_x
        x = self.layer4(x)  # conv5_x

        # 后缀
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
```

### 8.5 构造各版本

```python
def resnet18(num_classes=1000):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)

def resnet34(num_classes=1000):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)

def resnet50(num_classes=1000):
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)

def resnet101(num_classes=1000):
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes)

def resnet152(num_classes=1000):
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes)


# 验证
if __name__ == "__main__":
    model = resnet50(num_classes=1000)
    x = torch.randn(1, 3, 224, 224)
    y = model(x)
    print(f"输入: {x.shape}")        # [1, 3, 224, 224]
    print(f"输出: {y.shape}")        # [1, 1000]
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    # ResNet-50 约 25.56M 参数
```

> [!tip] 直接用 torchvision
> 实际项目中无需手写，直接用 `torchvision.models.resnet50(weights='IMAGENET1K_V1')` 即可加载预训练权重。手写实现的目的是理解结构。

---

## 9. 常见陷阱与解决方案

| 陷阱 | 表现 | 原因 | 解决方案 |
|------|------|------|----------|
| 维度不匹配报错 | `RuntimeError: output size (...) must match input size (...)` | shortcut 输出与主路径输出形状不一致 | 当 stride≠1 或通道变化时，shortcut 用 1x1 conv（带对应 stride）对齐 |
| shortcut 忘记下采样 | 下采样块输出空间翻倍 | shortcut 用了恒等，但主路径 stride=2 缩小了 | 在 `_make_layer` 中对第一个块构造 downsample |
| BN 位置错误 | 训练不收敛 / 精度大幅下降 | BN 放在 ReLU 之后，或漏掉 BN | 严格遵循 Conv → BN → ReLU 顺序；详见 [[BatchNorm详解]] |
| Conv 带 bias 冗余 | 参数略多，无精度损失 | Conv 后跟 BN，bias 被 BN 抵消 | Conv 设置 `bias=False` |
| 相加后再 ReLU 漏掉 | shortcut 不是严格恒等，深层训练变差 | 忘记相加后激活，或把 ReLU 放在相加前 | 相加（`out + identity`）后再过 ReLU |
| Bottleneck 下采样放错层 | 计算量增大 | stride=2 放在 1x1 而非 3x3 | stride 只放在 3x3 卷积上（`self.conv2`）|
| expansion 用错 | 通道数对不上 | BasicBlock 用了 expansion=4 或 Bottleneck 用了 1 | BasicBlock.expansion=1，Bottleneck.expansion=4 |
| 第一块 stride 设置错误 | conv2_x 空间被错误缩小 | conv2_x 第一个块设了 stride=2 | conv2_x（layer1）stride=1，只有 layer2/3/4 第一个块 stride=2 |
| 预训练权重加载失败 | `Missing key(s)` / `Unexpected key(s)` | 自定义结构与官方命名不一致 | 严格按 torchvision 的层命名，或用 `strict=False` |
| 训练时 loss 不下降 | 梯度消失或学习率过大 | 未用 BN / 初始化不当 / lr 过大 | 用 Kaiming 初始化 + BN + 合理 lr（0.1 + SGD）|

> [!warning] 最常见的坑：downsample
> 初学者实现 ResNet 最容易踩的坑就是 **shortcut 的 downsample**。记住一个判断准则：
> ```
> if stride != 1 or inplanes != planes * expansion:
>     shortcut 需要 1x1 conv 对齐
> else:
>     shortcut 是恒等（直接相加）
> ```
> 只要主路径输出的形状 `[planes*expansion, H/stride, W/stride]` 与输入 `[inplanes, H, W]` 不一致，就必须用 1x1 conv 把输入变成相同形状。

---

## 10. 关键概念速查表

| 概念 | 一句话解释 | 关键公式/要点 |
|------|-----------|---------------|
| 残差连接 | 输入跳过若干层直接加到输出上 | $H(x) = F(x) + x$ |
| 残差 | 期望输出与输入的差值 | $F(x) = H(x) - x$ |
| 退化问题 | 网络加深后训练误差反而升高 | 非过拟合，是优化困难 |
| shortcut | 残差块中的直通路径 | 恒等映射或 1x1 conv |
| BasicBlock | 两层 3x3 的残差块 | expansion=1，用于 ResNet-18/34 |
| Bottleneck | 1x1→3x3→1x1 的残差块 | expansion=4，用于 ResNet-50/101/152 |
| expansion | 输出通道相对中间通道的倍数 | BasicBlock=1，Bottleneck=4 |
| downsample | shortcut 上的 1x1 conv | 对齐通道和空间尺寸 |
| 梯度直达 | shortcut 让梯度有 `+1` 项 | $\frac{\partial x_{l+1}}{\partial x_l} = 1 + \frac{\partial F}{\partial x_l}$ |
| Pre-activation | BN/ReLU 放卷积前 | shortcut 为纯恒等，可训上千层 |
| DenseNet | 残差改为通道拼接 | $x_l = [x_0, \dots, x_{l-1}, F(x_{l-1})]$ |
| Highway | 带 gate 的残差 | $y = T(x)H(x) + (1-T(x))x$ |
| GAP | 全局平均池化 | [C,H,W] → [C,1,1]，替代展平+FC |
| Stochastic Depth | 随机丢弃残差块 | 只保留 shortcut，正则化 |

---

## 11. 下一步学习

理解 ResNet 后，建议按以下顺序继续深入学习：

1. **[[CNN完整流程详解]]** —— 回顾标准 CNN 的卷积、池化、GAP 流程，对比 ResNet 在哪里加了 shortcut，理解 ResNet 是 CNN 的自然延伸。
2. **[[卷积计算详解]]** —— 深入理解卷积核尺寸、步长、padding 如何影响输出尺寸，搞清 ResNet 各 stage 的空间下采样是怎么算出来的。
3. **[[BatchNorm详解]]** —— ResNet 每个卷积后都跟 BN，BN 的位置、作用、训练/推理差异直接影响 ResNet 的训练效果，必须搞懂。
4. **[[感受野计算]]** —— ResNet 通过多次 stride=2 下采样逐步扩大感受野，理解感受野才能解释为什么深层网络能"看到"整张图。

> [!tip] 学习路线建议
> ResNet 是现代深度学习的基石。掌握它之后，你会发现 **Transformer 中的 Add & Norm、ViT 中的残差连接** 本质上都是同一个思想的不同应用。建议在阅读 [[Transformer完整流程详解]] 和 [[ViT完整流程详解]] 时，回想 ResNet 的 shortcut，体会"残差连接是通用组件"这一深刻认识。
>
> 类比收尾：运镜小车有了直通线（shortcut）后，无论加多少个中继处理器，原始视频信号都能直达控制中心。这就是 ResNet 给深度学习带来的礼物——**让深度不再是一种奢侈**。
