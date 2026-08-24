---
tags:
  - 深度学习
  - CNN
  - ResNet
  - 残差连接
  - BasicBlock
  - PyTorch
created: 2026-08-21
aliases:
  - ResNet-18
  - ResNet-34
  - 残差网络完整流程
  - BasicBlock流程
---

# ResNet-18/34 完整流程详解

> [!abstract] 概述
> 本文对照 [[CNN完整流程详解]] 的结构，详细拆解 **ResNet-18/34** 从输入到输出的完整流程。以 ImageNet 猫图分类为例，配合 PyTorch 代码和逐层维度变化，讲清残差块（BasicBlock）的内部结构、shortcut 对齐、误差计算与反向传播。
>
> 残差连接的数学原理和退化问题分析详见 [[ResNet详解]]，本文聚焦**"数据怎么流过 ResNet-18/34 的每一层"**。

## 流程总览

```mermaid
flowchart TD
    S0["输入: 猫图 RGB<br/>[3, 224, 224]"] --> C1

    subgraph STEM["Stem 粗扫"]
        C1["Conv 7×7 s2 3→64<br/>[64, 112, 112]"] --> B1["BN + ReLU"]
        B1 --> M1["MaxPool 3×3 s2<br/>[64, 56, 56]"]
    end

    M1 --> B1A

    subgraph S1["Stage 1 conv2_x"]
        B1A["BasicBlock 64ch s1<br/>[64, 56, 56]"] --> B1B["BasicBlock 64ch s1<br/>[64, 56, 56]"]
    end

    B1B --> B2A

    subgraph S2["Stage 2 conv3_x"]
        B2A["BasicBlock 128ch s2 下采样<br/>[128, 28, 28]"] --> B2B["BasicBlock 128ch s1<br/>[128, 28, 28]"]
    end

    B2B --> B3A

    subgraph S3["Stage 3 conv4_x"]
        B3A["BasicBlock 256ch s2 下采样<br/>[256, 14, 14]"] --> B3B["BasicBlock 256ch s1<br/>[256, 14, 14]"]
    end

    B3B --> B4A

    subgraph S4["Stage 4 conv5_x"]
        B4A["BasicBlock 512ch s2 下采样<br/>[512, 7, 7]"] --> B4B["BasicBlock 512ch s1<br/>[512, 7, 7]"]
    end

    B4B --> G1

    subgraph HEAD["分类头"]
        G1["GAP 全局平均池化<br/>[512, 1, 1]"] --> F1["Flatten<br/>[512]"]
        F1 --> L1["Linear 512→1000<br/>[1000]"]
        L1 --> LOSS["CrossEntropyLoss<br/>→ 标量 Loss"]
    end

    LOSS --> BACK["反向传播<br/>更新所有参数"]

    style S0 fill:#e1f5fe
    style STEM fill:#f3e5f5
    style S1 fill:#e8f5e9
    style S2 fill:#e8f5e9
    style S3 fill:#e8f5e9
    style S4 fill:#e8f5e9
    style HEAD fill:#fff3e0
    style LOSS fill:#fce4ec
    style BACK fill:#c8e6c9
```

> [!note] 图中每个 Stage 只画了 2 个 BasicBlock（ResNet-18 的配置）
> ResNet-34 的差异仅是每个 Stage 块数更多，见下方对比表。每个 Stage 的**第一个块**负责下采样（s2），其余块都是 s1。

> [!tip] ResNet-18 vs ResNet-34 的唯一区别
> 两个网络用**完全相同的 BasicBlock**，区别只是每个 Stage 堆叠的块数不同：
>
> | 网络 | Stage 1 | Stage 2 | Stage 3 | Stage 4 | 总层数 |
> |------|---------|---------|---------|---------|--------|
> | ResNet-18 | 2 块 | 2 块 | 2 块 | 2 块 | 18 |
> | ResNet-34 | 3 块 | 4 块 | 6 块 | 3 块 | 34 |
>
> 层数计算：1 (conv1) + (2+2+2+2)×2 (BasicBlock 各 2 层卷积) + 1 (FC) = 18

---

## 第 0 步：数据输入

与 [[CNN完整流程详解]] 完全一致：

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),                             # [0, 1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # ImageNet 均值
                         std=[0.229, 0.224, 0.225])     # ImageNet 标准差
])
```

输入张量：$X \in \mathbb{R}^{B \times 3 \times 224 \times 224}$（batch=32 时为 `[32, 3, 224, 224]`）

---

## 第 1 步：Stem（粗扫阶段）

ResNet-18/34 的 Stem 与标准 CNN 完全一样——大核卷积 + 池化，快速缩小空间。

### 1.1 Conv 7×7 + BN + ReLU

```python
self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
self.bn1 = nn.BatchNorm2d(64)
self.relu = nn.ReLU(inplace=True)
```

| 参数 | 值 | 说明 |
|------|-----|------|
| in_channels | 3 | RGB 输入 |
| out_channels | 64 | 64 个 7×7 卷积核 |
| stride | 2 | 空间减半 |
| padding | 3 | 保持尺寸公式成立 |
| bias | False | 后面接 BN，偏置冗余 |

输出尺寸：$H_{out} = \lfloor \frac{224 + 2 \times 3 - 7}{2} \rfloor + 1 = 112$

**形状变化**：`[B, 3, 224, 224]` → `[B, 64, 112, 112]`

> [!note] 为什么 bias=False？
> Conv 后面紧跟 BatchNorm，BN 的 $\beta$ 参数已经起到了偏置的作用。Conv 再加 bias 是冗余的，白白增加参数。

### 1.2 MaxPool 3×3

```python
self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
```

输出尺寸：$H_{out} = \lfloor \frac{112 + 2 \times 1 - 3}{2} \rfloor + 1 = 56$

**形状变化**：`[B, 64, 112, 112]` → `[B, 64, 56, 56]`

### 1.3 Stem 权重初始化

| 参数 | 初始化方式 | 理由 |
|------|-----------|------|
| conv1 权重 $W$ | Kaiming Normal ($\text{mode}=\text{fan\_out}, \text{nonlinearity}=\text{relu}$) | 适配 ReLU 激活的方差传播 |
| bn1 权重 $\gamma$ | 1 | 归一化后缩放保持方差 |
| bn1 偏置 $\beta$ | 0 | 归一化后平移从零开始 |

```python
for m in self.modules():
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
```

> [!important] Kaiming 初始化为什么用 fan_out？
> ResNet 使用 fan_out 而非默认的 fan_in，是因为前向传播时输出的方差需要稳定（fan_out 考虑输出通道数）。fan_in 在反向传播时稳定梯度方差，fan_out 在前向传播时稳定激活值方差。ResNet 原论文选择 fan_out 是经验上更稳定的选择。

> [!important] CNN的粗扫阶段为什吗不用残差连接？
> 输入和输出形状不匹配。
> 已经是最上层了。
> 粗扫专心负责降采样。

---

## 第 2 步：BasicBlock 详解（核心组件）

ResNet-18/34 的四个 Stage 全部由 **BasicBlock** 堆叠而成。理解一个 BasicBlock，就理解了整个网络的核心。

### 2.1 BasicBlock 结构

一个 BasicBlock = 两个 3×3 卷积 + 一条 shortcut：

```mermaid
flowchart TD
    X["输入 x<br/>[C_in, H, W]"] --> C1["Conv 3×3, stride=s, C_in→C_out<br/>+ BN + ReLU"]
    X --> SC["shortcut<br/>identity 或 1×1 conv"]
    C1 --> C2["Conv 3×3, stride=1, C_out→C_out<br/>+ BN"]
    C2 --> ADD(("+"))
    SC --> ADD
    ADD --> R["ReLU"]
    R --> Y["输出 y = F(x) + x<br/>[C_out, H/s, W/s]"]

    style X fill:#e1f5fe
    style Y fill:#c8e6c9
    style SC fill:#fff3e0
    style ADD fill:#fce4ec
    style C1 fill:#f3e5f5
    style C2 fill:#f3e5f5
```

### 2.2 两条路径

| 路径 | 作用 | 操作 |
|------|------|------|
| **主路径 F(x)** | 学习残差变换 | Conv3×3 → BN → ReLU → Conv3×3 → BN |
| **捷径 shortcut** | 保留原始信息 | 恒等映射（直接传）或 1×1 Conv（对齐形状）|

最终输出：$y = \text{ReLU}(F(x) + \text{shortcut}(x))$

V2版本：残差链接在激活函数之后。

> [!example] 类比：图片修图
> 你拿到一张原始照片（输入 x），想让修图软件自动调色。
> - **主路径 F(x)** = 修图软件做的调整（调亮度、加滤镜）
> - **shortcut** = 原始照片直接传过来
> - **相加** = 最终输出 = 原始照片 + 修图软件的调整量
>
> 如果修图软件发现"不需要调"（F(x)≈0），输出 ≈ 原始照片（恒等映射），至少不会更差。如果需要调，只学"调整量"比从头学"整张图怎么变"容易得多。

### 2.3 shortcut 什么时候需要 1×1 Conv？

| 情况 | 输入输出形状 | shortcut 方式 | 例子 |
|------|-------------|---------------|------|
| 通道不变 + stride=1 | `[C, H, W]` → `[C, H, W]` | **恒等映射**（直接传 x） | Stage 内部第 2 个块及之后 |
| 通道变 或 stride=2 | `[C_in, H, W]` → `[C_out, H/2, W/2]` | **1×1 Conv, stride=2** | 每个 Stage 的第一个块 |

```python
# shortcut 的选择逻辑
if stride != 1 or in_channels != out_channels:
    # 形状变了：需要 1x1 conv 对齐
    self.shortcut = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
        nn.BatchNorm2d(out_channels)
    )
else:
    # 形状没变：直接传
    self.shortcut = nn.Identity()
```

> [!warning] 1×1 Conv 的 stride 必须和主路径第一个 Conv 的 stride 一致
> 主路径第一个 Conv 用 stride=2 下采样时，shortcut 的 1×1 Conv 也必须用 stride=2，否则两条路径的空间尺寸不一致，无法相加。

### 2.4 BasicBlock 权重初始化

| 参数 | 形状 | 初始化 | 理由 |
|------|------|--------|------|
| conv1 权重 | $[C_{out}, C_{in}, 3, 3]$ | Kaiming Normal (fan_out, relu) | 保持前向方差 |
| conv1 bias | — | 无 (bias=False) | 后接 BN |
| bn1 权重 $\gamma$ | $[C_{out}]$ | 1 | 保持方差 |
| bn1 偏置 $\beta$ | $[C_{out}]$ | 0 | 从零开始 |
| conv2 权重 | $[C_{out}, C_{out}, 3, 3]$ | Kaiming Normal (fan_out, relu) | 同上 |
| conv2 bias | — | 无 | 后接 BN |
| bn2 权重 $\gamma$ | $[C_{out}]$ | 1 | 同上 |
| bn2 偏置 $\beta$ | $[C_{out}]$ | 0 | 同上 |
| shortcut 1×1 conv 权重 | $[C_{out}, C_{in}, 1, 1]$ | Kaiming Normal | 对齐路径也需要合理初始化 |
| shortcut BN 权重 $\gamma$ | $[C_{out}]$ | 1 | 同上 |
| shortcut BN 偏置 $\beta$ | $[C_{out}]$ | 0 | 同上 |

> [!note] 最后一个 Conv 的 BN 初始化为零的技巧
> 在 ResNet v2 论文中，何恺明提出将每个残差块**最后一个 BN 的 $\gamma$ 初始化为 0**。这样初始时 F(x)=0，残差块变成纯恒等映射，训练初期更稳定。PyTorch 官方实现默认不这么做，但这是提升深层网络训练稳定性的已知技巧。

---

## 第 3 步：逐层维度拆解（ResNet-18，完整版）

以 batch=32、ImageNet 1000 类为例，完整追踪数据流过 ResNet-18 的每一步。

### 3.1 Stem

| 步骤      | 操作            | 输入形状                 | 输出形状                 |
| ------- | ------------- | -------------------- | -------------------- |
| 输入      | 预处理           | —                    | `[32, 3, 224, 224]`  |
| Conv1   | 7×7, s2, 3→64 | `[32, 3, 224, 224]`  | `[32, 64, 112, 112]` |
| BN1     | —             | `[32, 64, 112, 112]` | `[32, 64, 112, 112]` |
| ReLU    | —             | `[32, 64, 112, 112]` | `[32, 64, 112, 112]` |
| MaxPool | 3×3, s2       | `[32, 64, 112, 112]` | `[32, 64, 56, 56]`   |

### 3.2 Stage 1: conv2_x（2 个 BasicBlock，通道 64，空间 56）

**Block 1**（stride=1，通道不变 64→64，shortcut=identity）：

| 步骤 | 操作 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| 输入 | — | `[32, 64, 56, 56]` | — |
| Conv 3×3 s1 | 64→64 | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| BN + ReLU | — | — | `[32, 64, 56, 56]` |
| Conv 3×3 s1 | 64→64 | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| BN | — | — | `[32, 64, 56, 56]` |
| shortcut | identity | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| **相加 + ReLU** | — | — | `[32, 64, 56, 56]` |

**Block 2**（stride=1，通道不变 64→64，shortcut=identity）：

| 步骤 | 操作 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| 输入 | — | `[32, 64, 56, 56]` | — |
| Conv 3×3 s1 | 64→64 | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| BN + ReLU | — | — | `[32, 64, 56, 56]` |
| Conv 3×3 s1 | 64→64 | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| BN | — | — | `[32, 64, 56, 56]` |
| shortcut | identity | `[32, 64, 56, 56]` | `[32, 64, 56, 56]` |
| **相加 + ReLU** | — | — | `[32, 64, 56, 56]` |

> [!note] Stage 1 的特殊之处
> Stage 1 的第一个 Block 虽然标记为"第一个块"，但 stride=1 且通道不变（64→64），所以 shortcut 是 identity。这与 ResNet-50 不同——ResNet-50 的 Stage 1 第一个 Block 需要 1×1 conv 把 64 升到 256。

### 3.3 Stage 2: conv3_x（2 个 BasicBlock，通道 128，空间 56→28）

**Block 1**（stride=2，通道变 64→128，shortcut=1×1 conv）：

| 步骤 | 操作 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| 输入 | — | `[32, 64, 56, 56]` | — |
| Conv 3×3 **s2** | 64→128 | `[32, 64, 56, 56]` | `[32, 128, 28, 28]` |
| BN + ReLU | — | — | `[32, 128, 28, 28]` |
| Conv 3×3 s1 | 128→128 | `[32, 128, 28, 28]` | `[32, 128, 28, 28]` |
| BN | — | — | `[32, 128, 28, 28]` |
| shortcut 1×1 **s2** | 64→128 | `[32, 64, 56, 56]` | `[32, 128, 28, 28]` |
| shortcut BN | — | — | `[32, 128, 28, 28]` |
| **相加 + ReLU** | — | — | `[32, 128, 28, 28]` |

**Block 2**（stride=1，通道不变 128→128，shortcut=identity）：

与 Stage 1 Block 2 模式相同，只是通道从 64 变成 128，空间从 56 变成 28。输出 `[32, 128, 28, 28]`。

### 3.4 Stage 3: conv4_x（2 个 BasicBlock，通道 256，空间 28→14）

**Block 1**（stride=2，通道变 128→256，shortcut=1×1 conv）：

| 步骤 | 操作 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| 输入 | — | `[32, 128, 28, 28]` | — |
| Conv 3×3 s2 | 128→256 | `[32, 128, 28, 28]` | `[32, 256, 14, 14]` |
| BN + ReLU | — | — | `[32, 256, 14, 14]` |
| Conv 3×3 s1 | 256→256 | `[32, 256, 14, 14]` | `[32, 256, 14, 14]` |
| BN | — | — | `[32, 256, 14, 14]` |
| shortcut 1×1 s2 | 128→256 | `[32, 128, 28, 28]` | `[32, 256, 14, 14]` |
| shortcut BN | — | — | `[32, 256, 14, 14]` |
| **相加 + ReLU** | — | — | `[32, 256, 14, 14]` |

**Block 2**：identity shortcut，输出 `[32, 256, 14, 14]`。

### 3.5 Stage 4: conv5_x（2 个 BasicBlock，通道 512，空间 14→7）

**Block 1**（stride=2，通道变 256→512，shortcut=1×1 conv）：

| 步骤 | 操作 | 输入形状 | 输出形状 |
|------|------|----------|----------|
| Conv 3×3 s2 | 256→512 | `[32, 256, 14, 14]` | `[32, 512, 7, 7]` |
| shortcut 1×1 s2 | 256→512 | `[32, 256, 14, 14]` | `[32, 512, 7, 7]` |
| **输出** | — | — | `[32, 512, 7, 7]` |

**Block 2**：identity shortcut，输出 `[32, 512, 7, 7]`。

### 3.6 维度变化总览

```mermaid
flowchart LR
    A["[3, 224, 224]<br/>输入"] -->|Conv7x7 s2| B["[64, 112, 112]"]
    B -->|MaxPool s2| C["[64, 56, 56]"]
    C -->|Stage1: 2×BB s1| D["[64, 56, 56]"]
    D -->|Stage2: 2×BB s2| E["[128, 28, 28]"]
    E -->|Stage3: 2×BB s2| F["[256, 14, 14]"]
    F -->|Stage4: 2×BB s2| G["[512, 7, 7]"]
    G -->|GAP| H["[512, 1, 1]"]
    H -->|Flatten| I["[512]"]
    I -->|FC| J["[1000]"]

    style A fill:#e1f5fe
    style G fill:#e8f5e9
    style J fill:#fff3e0
```

| 步骤 | 操作 | 输出形状 | 空间 | 通道 |
|------|------|----------|------|------|
| 输入 | 预处理 | `[3, 224, 224]` | 224×224 | 3 |
| Conv1 | 7×7, s2 | `[64, 112, 112]` | 112×112 | 64 |
| MaxPool | 3×3, s2 | `[64, 56, 56]` | 56×56 | 64 |
| Stage1 | 2×BB, s1 | `[64, 56, 56]` | 56×56 | 64 |
| Stage2 | 2×BB, s2 | `[128, 28, 28]` | 28×28 | 128 |
| Stage3 | 2×BB, s2 | `[256, 14, 14]` | 14×14 | 256 |
| Stage4 | 2×BB, s2 | `[512, 7, 7]` | 7×7 | 512 |
| GAP | AvgPool | `[512, 1, 1]` | 1×1 | 512 |
| Flatten | view | `[512]` | — | — |
| FC | Linear | `[1000]` | — | — |

> [!important] 与 [[CNN完整流程详解]] 的对比
> 空间和通道的变化规律完全一样（224→7，3→512），区别仅在于：标准 CNN 的每个 Stage 是"普通卷积堆叠"，ResNet 换成了"带 shortcut 的 BasicBlock 堆叠"。

---

## 第 4 步：分类头（GAP + FC）

```python
self.gap = nn.AdaptiveAvgPool2d(1)    # [B, 512, 7, 7] → [B, 512, 1, 1]
self.fc = nn.Linear(512, 1000)         # [B, 512] → [B, 1000]
```

| 步骤 | 操作 | 形状变化 |
|------|------|----------|
| GAP | 每个通道 7×7 取平均 | `[32, 512, 7, 7]` → `[32, 512, 1, 1]` |
| Flatten | 去掉最后两维 | `[32, 512, 1, 1]` → `[32, 512]` |
| FC | 全连接 | `[32, 512]` → `[32, 1000]` |

FC 权重初始化：

| 参数 | 形状 | 初始化 |
|------|------|--------|
| $W_{fc}$ | $[512, 1000]$ | 正态分布 $\mathcal{N}(0, 0.01)$ |
| $b_{fc}$ | $[1000]$ | 0 |

---

## 第 5 步：误差计算

```python
criterion = nn.CrossEntropyLoss()
logits = model(images)        # [32, 1000]
loss = criterion(logits, labels)  # 标量
```

### 5.1 CrossEntropyLoss 内部流程

$$
\text{Loss} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(z_{i,y_i})}{\sum_{c=1}^{C} \exp(z_{i,c})}
$$

| 步骤 | 操作 | 形状 |
|------|------|------|
| Logits $z$ | FC 输出 | `[32, 1000]` |
| Softmax | 逐行归一化 | `[32, 1000]` |
| 取对数 | $\log p$ | `[32, 1000]` |
| NLLLoss | 取标签对应位置取负 | 标量 |

> [!warning] 不要手动加 Softmax
> `CrossEntropyLoss` 内部已集成 `LogSoftmax + NLLLoss`。直接传 Logits。

### 5.2 损失值的物理意义

初始时（随机权重），Loss ≈ $\log(1000) \approx 6.9$（1000 类均匀分布的交叉熵）。训练好的模型 Loss 通常在 0.5~1.5 之间。

---

## 第 6 步：反向传播与参数更新

```mermaid
flowchart TD
    LOSS["Loss 标量"] -->|"∂L/∂z"| GRAD_FC["FC 层梯度<br/>[32, 1000]"]
    GRAD_FC -->|"∂L/∂W_fc"| GRAD_GAP["GAP 梯度<br/>[32, 512]"]
    GRAD_GAP -->|"∂L/∂x_stage4"| G4["Stage4 反向<br/>每个 BasicBlock"]
    G4 -->|"残差梯度分流"| S4M["主路径梯度<br/>∂F/∂x"]
    G4 -->|"残差梯度分流"| S4S["shortcut 梯度<br/>直接传回 +1"]
    S4M --> G3["Stage3 反向"]
    S4S --> G3
    G3 --> G2["Stage2 反向"]
    G2 --> G1["Stage1 反向"]
    G1 --> G0["Stem 反向"]
    G0 --> OPT["优化器更新所有参数<br/>SGD/Momentum/AdamW"]

    style LOSS fill:#fce4ec
    style S4M fill:#fff3e0
    style S4S fill:#e8f5e9
    style OPT fill:#c8e6c9
```

### 6.1 残差连接的反向传播

残差块前向：$y = F(x) + \text{shortcut}(x)$

反向梯度：

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial F(x)}{\partial x} + \frac{\partial \mathcal{L}}{\partial y} \cdot \underbrace{\frac{\partial \text{shortcut}(x)}{\partial x}}_{\text{identity 时 = 1}}$$

> [!important] shortcut 梯度 = 1 的意义
> 当 shortcut 是 identity（恒等映射），$\frac{\partial \text{shortcut}(x)}{\partial x} = 1$。即使主路径的梯度 $\frac{\partial F}{\partial x}$ 趋近 0，梯度仍然能以 1 的系数无损通过 shortcut 回传到前面的层。这就是 ResNet 能训练深层网络的核心原因。

### 6.2 更新流程

```python
optimizer.zero_grad()     # 清空梯度
loss.backward()           # 反向传播：自动计算所有参数的梯度
optimizer.step()          # 优化器更新参数：θ ← θ - lr · ∇_θ L
```

| 优化器 | 学习率 | 调度 | 说明 |
|--------|--------|------|------|
| SGD + Momentum | 0.1 | cosine annealing | ResNet 原论文使用 |
| AdamW | 1e-3 | cosine + warmup | 更常用，收敛更快 |

---

## 第 7 步：参数汇总

### 7.1 单个 BasicBlock 参数量

以通道 $C$、stride=1（identity shortcut）的 BasicBlock 为例：

| 组件 | 参数 | 形状 | 参数量 |
|------|------|------|--------|
| **conv1** | $W_1$ | $[C, C, 3, 3]$ | $9C^2$ |
| | bias | — | 0 (bias=False) |
| **bn1** | $\gamma_1, \beta_1$ | $[C]$ × 2 | $2C$ |
| **conv2** | $W_2$ | $[C, C, 3, 3]$ | $9C^2$ |
| | bias | — | 0 |
| **bn2** | $\gamma_2, \beta_2$ | $[C]$ × 2 | $2C$ |
| **shortcut** | — | — | 0 (identity) |
| **合计** | | | $18C^2 + 4C$ |

带 1×1 conv 的下采样 Block（$C_{in} \to C_{out}$）：

| 组件 | 参数量 |
|------|--------|
| conv1 (3×3, $C_{in}→C_{out}$) | $9 C_{in} C_{out}$ |
| bn1 | $2 C_{out}$ |
| conv2 (3×3, $C_{out}→C_{out}$) | $9 C_{out}^2$ |
| bn2 | $2 C_{out}$ |
| shortcut 1×1 conv ($C_{in}→C_{out}$) | $C_{in} C_{out}$ |
| shortcut BN | $2 C_{out}$ |
| **合计** | $9 C_{in} C_{out} + 9 C_{out}^2 + C_{in} C_{out} + 4 C_{out}$ |

### 7.2 ResNet-18 全模型参数汇总

| 组件 | 参数量 | 说明 |
|------|--------|------|
| Stem (conv1 + bn1) | 9,408 + 128 = 9,536 | 7×7×3×64 + 2×64 |
| Stage1 Block1 (64→64, identity) | 74,496 | $18 \times 64^2 + 4 \times 64$ |
| Stage1 Block2 (64→64, identity) | 74,496 | 同上 |
| Stage2 Block1 (64→128, 1×1 conv) | 230,400 | $9 \times 64 \times 128 + 9 \times 128^2 + 64 \times 128 + 4 \times 128$ |
| Stage2 Block2 (128→128, identity) | 295,936 | $18 \times 128^2 + 4 \times 128$ |
| Stage3 Block1 (128→256, 1×1 conv) | 919,040 | $9 \times 128 \times 256 + 9 \times 256^2 + 128 \times 256 + 4 \times 256$ |
| Stage3 Block2 (256→256, identity) | 1,180,672 | $18 \times 256^2 + 4 \times 256$ |
| Stage4 Block1 (256→512, 1×1 conv) | 3,673,088 | $9 \times 256 \times 512 + 9 \times 512^2 + 256 \times 512 + 4 \times 512$ |
| Stage4 Block2 (512→512, identity) | 4,722,176 | $18 \times 512^2 + 4 \times 512$ |
| GAP | 0 | 无参数 |
| FC (512→1000) | 513,000 | $512 \times 1000 + 1000$ |
| **总计** | **~11.7M** | 约 1170 万参数 |

> [!note] 对比 ResNet-50
> ResNet-50 用 Bottleneck（expansion=4），最终通道 2048，参数量约 2560 万。ResNet-18 用 BasicBlock（expansion=1），最终通道 512，参数量约 1170 万——不到 ResNet-50 的一半。

---

## 完整 PyTorch 代码

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ========== BasicBlock ==========
class BasicBlock(nn.Module):
    expansion = 1  # BasicBlock 输出通道 = 内部通道（无扩展）

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 主路径：两个 3×3 卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut：形状变了用 1×1 conv，没变用 identity
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 主路径
        out = self.relu(self.bn1(self.conv1(x)))    # Conv3×3 + BN + ReLU
        out = self.bn2(self.conv2(out))              # Conv3×3 + BN（不加 ReLU）
        # shortcut
        identity = self.shortcut(x)
        # 相加 + ReLU
        out = self.relu(out + identity)
        return out

# ========== ResNet-18/34 ==========
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=1000):
        super().__init__()
        self.in_channels = 64

        # Stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 4 个 Stage
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)  # conv2_x
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)  # conv3_x
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)  # conv4_x
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)  # conv5_x

        # 分类头
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """构建一个 Stage（多个 BasicBlock 堆叠）"""
        strides = [stride] + [1] * (num_blocks - 1)  # 第一个块用 stride，其余用 1
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
            self.in_channels = out_channels * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # Stem
        x = self.relu(self.bn1(self.conv1(x)))     # [B, 64, 112, 112]
        x = self.maxpool(x)                         # [B, 64, 56, 56]

        # 4 个 Stage
        x = self.layer1(x)    # [B, 64, 56, 56]
        x = self.layer2(x)    # [B, 128, 28, 28]
        x = self.layer3(x)    # [B, 256, 14, 14]
        x = self.layer4(x)    # [B, 512, 7, 7]

        # 分类头
        x = self.gap(x)                              # [B, 512, 1, 1]
        x = torch.flatten(x, 1)                      # [B, 512]
        x = self.fc(x)                               # [B, 1000]
        return x

# ========== 构建模型 ==========
def resnet18(num_classes=1000):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)

def resnet34(num_classes=1000):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)

# ========== 训练代码 ==========
model = resnet18(num_classes=10)  # 以 CIFAR-10 为例
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 优化器：SGD + Momentum + Weight Decay（ResNet 原论文配置）
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
criterion = nn.CrossEntropyLoss()

# 数据
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 训练循环
for epoch in range(100):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)

        logits = model(data)                    # 前向传播
        loss = criterion(logits, target)        # 计算损失

        optimizer.zero_grad()
        loss.backward()                         # 反向传播
        optimizer.step()                        # 更新参数

    scheduler.step()                            # 学习率调度
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
```

---

## ResNet-18 vs ResNet-34 对比

| 维度 | ResNet-18 | ResNet-34 |
|------|-----------|-----------|
| Stage 1 块数 | 2 | 3 |
| Stage 2 块数 | 2 | 4 |
| Stage 3 块数 | 2 | 6 |
| Stage 4 块数 | 2 | 3 |
| 总层数 | 18 | 34 |
| 参数量 | ~11.7M | ~21.3M |
| ImageNet Top-1 | ~69.8% | ~73.3% |
| 块类型 | BasicBlock | BasicBlock |
| Stem | 完全相同 | 完全相同 |
| 分类头 | 完全相同 | 完全相同 |

> [!tip] 选哪个？
> - 数据量小 / 算力有限 / 需要快速迭代 → ResNet-18
> - 追求精度 / 数据充足 → ResNet-34
> - 需要更高精度 → ResNet-50（但换 Bottleneck，参数翻倍）

---

## 标准 CNN vs ResNet 流程对比

| 维度 | 标准 CNN ([[CNN完整流程详解]]) | ResNet-18/34（本文） |
|------|------|------|
| **Stem** | Conv7×7 + BN + ReLU + MaxPool | 完全相同 |
| **Stage 内部** | 普通卷积堆叠 | BasicBlock（带 shortcut） |
| **shortcut** | 无 | 每个块都有一条 |
| **下采样** | Conv stride=2 | 第一个 BasicBlock 的 conv1 stride=2 |
| **分类头** | GAP + FC | 完全相同 |
| **梯度回传** | 必须穿过每层 | 可走 shortcut 直达 |
| **最大深度** | ~20 层开始退化 | 34 层无退化 |
| **参数量** | 取决于通道设计 | ~11.7M（18层）|

> [!important] ResNet = CNN + shortcut
> 从流程角度看，ResNet 和标准 CNN 的骨架完全一样——Stem → 4 个 Stage → GAP → FC。唯一的区别是 Stage 内部每个卷积块多了一条 shortcut。这条"多出来的线"解决了退化问题，让网络可以加深到 34、50、101 甚至 152 层。

---

## 常见陷阱

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| shortcut 形状不匹配 | 运行时报错 `shape mismatch` | stride 或通道不一致但用了 identity | 检查 stride 和通道是否变化，变化时用 1×1 conv |
| 1×1 conv 的 stride 忘了设 | 维度不匹配 | shortcut 空间没下采样 | 1×1 conv 的 stride 必须和主路径 conv1 一致 |
| 相加后 ReLU 位置错 | 精度下降 | ReLU 放在 BN 前或忘了加 | 严格按 `F(x) + x → ReLU` 顺序 |
| BN 的 $\gamma$ 全初始化为 0 | 训练不动 | 所有残差块输出为 0 | 只在最后一个 BN 用此技巧，其余 $\gamma=1$ |
| 忘记 `model.train()` / `model.eval()` | 训练精度低 / 测试精度低 | BN 用了错误的统计量 | 训练前 `train()`，测试前 `eval()` |
| 手动加 Softmax | Loss 不降 | 双重 Softmax | 直接传 Logits 给 CrossEntropyLoss |
| conv 的 bias=True | 多余参数 | 后接 BN 偏置冗余 | `bias=False` |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| BasicBlock | ResNet-18/34 的残差块：两个 3×3 卷积 + 一条 shortcut |
| shortcut | 把输入直接加到输出上，让梯度可以无损回传 |
| 恒等映射 shortcut | 输入输出形状一致时，直接传 x（零参数） |
| 1×1 conv shortcut | 输入输出形状不一致时，用 1×1 conv 对齐 |
| expansion | 输出通道 / 内部通道比，BasicBlock=1，Bottleneck=4 |
| 残差 F(x) | 网络实际学习的是 H(x) - x，而非直接学 H(x) |
| 梯度直通 | shortcut 的梯度恒为 1，梯度可以跳过中间层直达浅层 |
| Kaiming 初始化 | 适配 ReLU 的方差保持初始化，fan_out 模式 |
| `_make_layer` | 自动构建 Stage：第一个块下采样，其余块 stride=1 |
| Stem | conv1 + maxpool，负责初步粗扫 |
| GAP + FC | 全局平均池化 + 全连接，负责最终分类 |

---

## 下一步学习

- [[CNN完整流程详解]] — 标准 CNN 流程，ResNet 的骨架基础
- [[ResNet详解]] — 残差连接数学原理、退化问题、ResNet-50 Bottleneck 结构
- [[BatchNorm详解]] — BN 的内部机制，ResNet 每层都用到
- [[反向传播详解]] — 残差连接如何改变梯度传播路径
- [[感受野计算]] — ResNet 逐层感受野变化
- [[任务与函数选型指南]] — 分类任务用 CrossEntropy + Softmax
- [[优化器对比]] — SGD+Momentum vs AdamW 的选择
