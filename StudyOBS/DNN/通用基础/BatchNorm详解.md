---
tags:
  - 深度学习
  - BatchNorm
  - 归一化
  - CNN
  - PyTorch
created: 2026-07-22
aliases:
  - 批归一化
  - Batch Normalization
  - BN
  - LayerNorm
---

# BatchNorm 详解

> [!abstract] 概述
> Batch Normalization（批归一化，简称 BN）是 Sergey Ioffe 和 Christian Szegedy 于 2015 年提出的一种深度神经网络训练加速技术。其核心思想是：在网络的每一层输入处，对 mini-batch 内的数据进行标准化（减均值、除标准差），使激活值的分布保持稳定，从而允许使用更大的学习率、加速收敛，并带来一定的正则化效果。
>
> BN 几乎是现代深度学习模型的"标配"——在 [[CNN完整流程详解]] 中，BatchNorm2d 通常紧跟在卷积层之后；在分类网络、检测网络、分割网络中都能看到它的身影。理解 BN 的原理和正确用法，是掌握深度学习工程实践的关键一步。
>
> **一句话总结**：BN 让每一层的输入分布"保持稳定"，就像给运镜小车定期校准传感器一样，使后续层不必费力去适应不断变化的输入分布。

---

## 1. 内部协变量偏移（Internal Covariate Shift）

### 1.1 什么是协变量偏移

在机器学习中，**协变量偏移（Covariate Shift）** 指的是训练数据和测试数据的输入分布不一致的问题。当模型在分布 A 上训练、却在分布 B 上测试时，泛化性能会显著下降。

### 1.2 什么是内部协变量偏移

在深层神经网络中，即使训练数据的输入分布是固定的，随着训练过程中各层权重的不断更新，**每一层的输入分布也会不断变化**。这种现象被称为 **内部协变量偏移（Internal Covariate Shift, ICS）**。

> [!info] 类比：运镜小车传感器漂移
> 想象一辆在仓库中运镜的小车，它依赖多个传感器（摄像头、激光雷达、里程计）来判断位置。随着时间推移和使用次数增加，传感器的读数会发生**漂移**——原本读到 5 米的距离，现在可能读到 5.3 米。
>
> - 小车的控制系统就像神经网络的每一层
> - 传感器读数的漂移 = 内部协变量偏移
> - 后续层的"决策"依赖于前面层的输出，如果前面层的输出分布一直变，后面层就很难"学稳定"
>
> 这种漂移会导致小车走偏甚至撞墙。同理，ICS 会导致：
> 1. 训练时梯度饱和（如 Sigmoid 激活函数进入饱和区）
> 2. 学习率必须设得很小，否则训练不稳定
> 3. 参数初始化变得非常敏感
> 4. 训练收敛速度变慢

### 1.3 ICS 的具体影响

```
层1权重更新 → 层1输出分布变化 → 层2输入分布变化 → 层2需要重新适应
→ 层2权重更新 → 层2输出分布变化 → 层3输入分布变化 → ...（连锁反应）
```

- **激活函数饱和**：如果某层输入分布向正/负方向偏移，ReLU 之外的激活函数（如 Sigmoid、Tanh）容易进入饱和区，梯度趋近于 0，训练停滞。
- **学习率受限**：为了防止分布剧烈变化导致训练崩溃，不得不使用很小的学习率，拖慢收敛。
- **初始化敏感**：不同层的参数尺度差异大时，初始化稍有不当就会导致某些层激活值爆炸或消失。

> [!tip] BN 的解决思路
> 与其让每一层被动地适应输入分布的变化，不如**主动地**在每层输入处把分布"拉回"到标准正态分布附近，再通过可学习参数做适当缩放和平移。这就是 BatchNorm 的核心思想——**定期校准传感器**。

---

## 2. BatchNorm 数学原理

### 2.1 整体计算流程

BatchNorm 的计算可以分为三个步骤：

1. **计算 mini-batch 的均值和方差**
2. **标准化（Normalize）**
3. **缩放与平移（Scale and Shift）**

```mermaid
flowchart LR
    A["输入 x<br/>(batch内多个样本)"] --> B["计算 batch 均值 μ_B"]
    A --> C["计算 batch 方差 σ²_B"]
    B --> D["标准化<br/>x_hat = (x - μ_B) / √(σ²_B + ε)"]
    C --> D
    D --> E["缩放与平移<br/>y = γ * x_hat + β"]
    E --> F["输出 y"]

    style A fill:#e1f5fe
    style D fill:#fff3e0
    style F fill:#e8f5e9
    style B fill:#fce4ec
    style C fill:#fce4ec
    style E fill:#f3e5f5
```

### 2.2 第一步：计算均值

对于一个 mini-batch $B = \{x_1, x_2, \dots, x_m\}$，其中 $m$ 是 batch size，计算 batch 的均值：

$$
\mu_B = \frac{1}{m} \sum_{i=1}^{m} x_i
$$

### 2.3 第二步：计算方差

$$
\sigma_B^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2
$$

> [!note] 注意
> 这里的方差计算用的是**有偏估计**（除以 $m$ 而不是 $m-1$），因为这里的目的是标准化而非统计推断，有偏估计在高梯度移动下能保持更稳定。

### 2.4 第三步：标准化

将每个样本减去均值、除以标准差，得到标准化后的值：

$$
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}
$$

其中 $\epsilon$ 是一个很小的常数（通常为 $10^{-5}$），用于防止方差为 0 时出现除零错误。

标准化后，$\hat{x}$ 的分布近似为均值 0、方差 1 的标准正态分布。

### 2.5 第四步：缩放与平移（可学习的仿射变换）

如果仅仅是标准化，会限制网络的表达能力——有些层可能原本就需要非零均值或大方差的激活值。因此 BN 引入两个**可学习参数** $\gamma$（缩放）和 $\beta$（平移）：

$$
y_i = \gamma \hat{x}_i + \beta
$$

> [!info] 类比：校准后还能微调灵敏度
> 就像给传感器校准零点之后，你还能通过一个旋钮微调灵敏度——
> - $\gamma$ = 灵敏度旋钮（控制输出的"放大/缩小"幅度，即方差）
> - $\beta$ = 零点旋钮（控制输出的"基准偏移"，即均值）
>
> 如果某一层确实需要非标准的分布，网络可以通过学习让 $\gamma = \sqrt{\sigma_B^2 + \epsilon}$、$\beta = \mu_B$ 来**完全恢复原始分布**。因此 BN 的加入不会降低模型的表达能力，只会增加灵活性。

### 2.6 参数维度说明

| 参数 | 含义 | 是否可学习 |
|------|------|-----------|
| $\mu_B$ | batch 均值 | 否（统计量） |
| $\sigma_B^2$ | batch 方差 | 否（统计量） |
| $\epsilon$ | 数值稳定常数 | 否（超参数） |
| $\gamma$ | 缩放因子（scale） | 是 |
| $\beta$ | 平移因子（shift） | 是 |

### 2.7 完整公式汇总

$$
\boxed{
\begin{aligned}
\mu_B &= \frac{1}{m} \sum_{i=1}^{m} x_i \\
\sigma_B^2 &= \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_B)^2 \\
\hat{x}_i &= \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} \\
y_i &= \gamma \hat{x}_i + \beta
\end{aligned}
}
$$

---

## 3. 训练 vs 推理模式

### 3.1 为什么需要两种模式

BN 的标准化依赖 mini-batch 的统计量（均值和方差）。但在**推理（inference）阶段**，通常只输入单个样本或少量样本，无法计算有意义的 batch 统计量。因此 BN 在训练和推理时行为不同。

### 3.2 训练模式（model.train()）

在训练模式下，BN 的行为：
- 使用**当前 mini-batch** 的均值和方差进行标准化
- 同时用指数移动平均（EMA）更新 `running_mean` 和 `running_var`

> [!info] 类比：长期记忆的校准基准
> `running_mean` 和 `running_var` 就像小车的"长期记忆"——每次训练时用当前 batch 的读数更新它，逐渐积累一个**稳定的校准基准**。这个基准不依赖任何一次具体的 batch，而是整个训练过程的统计缩影。

更新公式：

$$
\text{running\_mean} = (1 - \text{momentum}) \cdot \text{running\_mean} + \text{momentum} \cdot \mu_B
$$

$$
\text{running\_var} = (1 - \text{momentum}) \cdot \text{running\_var} + \text{momentum} \cdot \sigma_B^2
$$

其中 `momentum` 默认为 0.1（PyTorch 中）。

### 3.3 推理模式（model.eval()）

在推理模式下，BN 的行为：
- **不再使用**当前 batch 的统计量
- 使用训练过程中累积的 `running_mean` 和 `running_var` 进行标准化

$$
\hat{x} = \frac{x - \text{running\_mean}}{\sqrt{\text{running\_var} + \epsilon}}
$$

$$
y = \gamma \hat{x} + \beta
$$

### 3.4 训练/推理模式对比流程图

```mermaid
flowchart TD
    subgraph 训练模式["model.train()"]
        T1["输入 batch"] --> T2["计算当前 batch 的 μ_B, σ²_B"]
        T2 --> T3["用 μ_B, σ²_B 标准化"]
        T3 --> T4["更新 running_mean / running_var<br/>(EMA)"]
        T4 --> T5["缩放平移 γ, β → 输出"]
    end

    subgraph 推理模式["model.eval()"]
        I1["输入（可为单个样本）"] --> I2["读取 running_mean, running_var"]
        I2 --> I3["用 running 统计量标准化"]
        I3 --> I4["缩放平移 γ, β → 输出"]
    end

    T4 -.->|"训练中累积"| I2

    style T2 fill:#fff3e0
    style T4 fill:#fce4ec
    style I2 fill:#e8f5e9
```

### 3.5 关键代码切换

```python
# 训练时
model.train()  # 启用 dropout，BN 使用 batch 统计量
for inputs, labels in train_loader:
    outputs = model(inputs)
    loss = criterion(outputs, labels)
    ...

# 推理/测试时
model.eval()  # 关闭 dropout，BN 使用 running 统计量
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        ...
```

> [!warning] 最常见的错误
> 忘记在验证/测试前调用 `model.eval()` 会导致：
> 1. BN 使用当前 batch 统计量，结果不稳定（每次结果不同）
> 2. Dropout 仍然生效，降低推理准确率
> 3. running_mean/running_var 会被验证数据"污染"
>
> 务必养成习惯：**训练前 `model.train()`，测试前 `model.eval()`**。
>
> 这两个方法到底切换了什么、`eval()` 与 `torch.no_grad()` 的区别、以及完整训练/验证骨架，见 [[PyTorch基础#5.4 model.train() 与 model.eval() 详解]]。

---

## 4. BatchNorm1d vs BatchNorm2d

### 4.1 维度区别

BN 的核心区别在于**沿哪个维度计算统计量**，这取决于输入数据的形状和语义。

| 类型 | 典型输入形状 | 统计量计算维度 | 适用场景 |
|------|-------------|---------------|---------|
| `BatchNorm1d` | `(N, C)` 或 `(N, C, L)` | 沿 batch（和序列）维度 | 全连接层（MLP/DNN）、一维序列 |
| `BatchNorm2d` | `(N, C, H, W)` | 沿 batch、H、W 维度 | 卷积层（CNN）图像特征图 |
| `BatchNorm3d` | `(N, C, D, H, W)` | 沿 batch、D、H、W 维度 | 3D 卷积（视频/医学图像） |

### 4.2 BatchNorm1d 详解

对于全连接层，输入形状为 `(N, C)`，其中 N 是 batch size，C 是特征数。

```
输入: (N, C)
     ↓
对每个特征维度 c，沿 N 方向计算 μ_c 和 σ²_c
     ↓
γ, β 的形状: (C,)
     ↓
输出: (N, C)
```

- 每个特征通道 $c$ 对应一组独立的 $\gamma_c$、$\beta_c$、$\text{running\_mean}_c$、$\text{running\_var}_c$
- 统计量的形状均为 `(C,)`

```python
import torch.nn as nn

# 全连接层后接 BN1d
bn = nn.BatchNorm1d(num_features=128)
# 输入: (batch_size=32, features=128)
x = torch.randn(32, 128)
out = bn(x)  # 输出: (32, 128)
```

### 4.3 BatchNorm2d 详解

对于卷积层，输入形状为 `(N, C, H, W)`，其中 C 是通道数，H、W 是特征图的高和宽。

```
输入: (N, C, H, W)
     ↓
对每个通道 c，沿 N、H、W 方向计算 μ_c 和 σ²_c
     ↓
γ, β 的形状: (C,)
     ↓
输出: (N, C, H, W)  — 同一通道内所有像素共享同一组统计量
```

> [!important] 为什么 CNN 沿通道归一化？
> 在 CNN 中，一个卷积核输出的整张特征图（H×W）可以看作一个"特征"。因此沿 N、H、W 三个维度计算统计量，等价于**对每个通道的特征图整体做归一化**。这保证了空间上的平移不变性——同一个像素位置在不同空间位置的处理是一致的。

```python
import torch.nn as nn

# 卷积层后接 BN2d
bn = nn.BatchNorm2d(num_features=64)
# 输入: (batch_size=32, channels=64, height=28, width=28)
x = torch.randn(32, 64, 28, 28)
out = bn(x)  # 输出: (32, 64, 28, 28)
```

### 4.4 对比总结

| 特性 | BatchNorm1d | BatchNorm2d |
|------|-------------|-------------|
| 输入形状 | `(N, C)` 或 `(N, C, L)` | `(N, C, H, W)` |
| 统计维度 | N（和 L） | N, H, W |
| 参数形状 | `(C,)` | `(C,)` |
| 典型位置 | Linear 之后 | Conv2d 之后 |
| 网络类型 | MLP / DNN | CNN |
| 归一化粒度 | 每个特征通道 | 每个特征通道（整张特征图） |

---

## 5. BatchNorm 的正则化效果

### 5.1 BN 为什么能减少过拟合

BN 虽然设计初衷是加速训练，但它带来一个意外的"副作用"——**正则化效果**，能在一定程度上减少过拟合。原因主要有以下几点：

### 5.2 Mini-batch 噪声的作用

在训练时，BN 使用的是**当前 mini-batch** 的统计量，而非整个数据集的真实统计量。由于每个 mini-batch 只是数据集的一个子集，其均值和方差会与真实值有**随机偏差**。

> [!info] 类比：运镜小车校准时的抖动
> 每次校准传感器时，小车只能在当前这段路上读取数据。由于路面情况不同，每次读到的"基准"都略有不同——这种**随机的抖动**反而让小车不会过度依赖某一种特定场景，学会了更鲁棒地适应各种路况。
>
> 同理，mini-batch 统计量的随机性给每个样本的标准化引入了**噪声**，迫使网络不要对任何一个样本过度拟合。

具体而言：
- 同一个样本在不同 epoch 中被分到不同的 mini-batch，其标准化结果会有差异
- 这种差异类似于一种**数据增强**，增加了训练数据的多样性
- 网络被迫学习对统计量波动的鲁棒性，从而提升泛化能力

### 5.3 与 Dropout 的关系

| 机制 | 噪声来源 | 正则化强度 |
|------|---------|-----------|
| Dropout | 随机置零神经元 | 较强 |
| BatchNorm | mini-batch 统计波动 | 较弱 |

> [!tip] 实践建议
> - 使用 BN 后，通常可以**减少或去掉 Dropout**，因为两者都有正则化作用，叠加可能导致过度正则化
> - 在 CNN 中，常见做法是 BN + 轻微 Dropout（如 0.1-0.3）
> - 如果 BN 已经带来足够正则化，可以完全不用 Dropout
> - 详见 [[过拟合与正则化]]

### 5.4 总结

BN 的正则化效果来自 mini-batch 估计的噪声，它使得：
1. 每个样本的归一化结果具有随机性
2. 网络学习到对输入分布波动的鲁棒性
3. 相当于一种隐式正则化，与显式正则化（L2、Dropout）互补

---

## 6. LayerNorm vs BatchNorm

### 6.1 核心区别

BatchNorm 和 LayerNorm 的根本区别在于**统计量的计算方向**：

```mermaid
flowchart LR
    subgraph BatchNorm["BatchNorm（沿 batch 归一化）"]
        direction TB
        BN_note["同一特征，跨样本统计<br/>μ, σ² 形状: (C,)"]
        BN_table["样本1 特征A | 特征B | 特征C<br/>样本2 特征A | 特征B | 特征C<br/>样本3 特征A | 特征B | 特征C<br/>↓ 沿列(样本方向)统计 ↓"]
    end

    subgraph LayerNorm["LayerNorm（沿特征归一化）"]
        direction TB
        LN_note["同一样本，跨特征统计<br/>μ, σ² 形状: (N,) 每样本独立"]
        LN_table["样本1 特征A | 特征B | 特征C → 统计<br/>样本2 特征A | 特征B | 特征C → 统计<br/>样本3 特征A | 特征B | 特征C → 统计<br/>↓ 沿行(特征方向)统计 ↓"]
    end

    style BatchNorm fill:#e1f5fe
    style LayerNorm fill:#fff3e0
```

### 6.2 对比表

| 特性 | BatchNorm | LayerNorm |
|------|-----------|-----------|
| 统计维度 | batch 维度（跨样本） | 特征维度（单样本内） |
| 依赖 batch size | 是（需要足够大的 batch） | 否（每个样本独立计算） |
| 训练/推理差异 | 有（需 running 统计量） | 无（训练推理行为一致） |
| 参数形状 | `(C,)` | `(C,)` 或逐元素 |
| 典型应用 | CNN、图像分类 | Transformer、RNN、NLP |
| 对序列长度 | 不友好 | 友好 |
| 正则化效果 | 有（batch 噪声） | 弱 |

### 6.3 为什么 Transformer 用 LayerNorm

> [!question] 为什么 Transformer 用 LayerNorm 而不是 BatchNorm？

原因有几点：

1. **序列长度可变**：NLP 任务中句子长度不固定，BatchNorm 沿 batch 维度统计时，不同长度的序列对齐困难。

2. **Batch size 限制**：NLP 模型通常参数量巨大，受显存限制 batch size 往往很小（甚至为 1）。BatchNorm 在小 batch 下统计量不可靠。

3. **训练/推理一致性**：LayerNorm 不依赖 batch 统计量，训练和推理行为完全一致，无需维护 running 统计量，更适合自回归生成场景。

4. **逐 token 独立性**：Transformer 中每个 token 的表示需要独立处理，LayerNorm 对每个 token 的特征维度归一化，符合这一语义。

5. **在线推理友好**：Transformer 常用于逐 token 生成（如 GPT），此时 batch_size=1，BatchNorm 完全失效，而 LayerNorm 仍然正常工作。

> [!example] 公式对比
> **BatchNorm**（对特征 $c$，沿 batch 统计）：
> $$\mu_c = \frac{1}{m}\sum_{i=1}^{m} x_{i,c}, \quad \hat{x}_{i,c} = \frac{x_{i,c} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}$$
>
> **LayerNorm**（对样本 $i$，沿特征统计）：
> $$\mu_i = \frac{1}{d}\sum_{c=1}^{d} x_{i,c}, \quad \hat{x}_{i,c} = \frac{x_{i,c} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}$$

> 深入了解 Transformer 中 LayerNorm 的使用，参见 [[Transformer完整流程详解]]。

---

## 7. 其他归一化方法

### 7.1 归一化方法家族总览

```mermaid
flowchart TD
    N["归一化方法"]
    N --> BN["BatchNorm<br/>沿 N 维度"]
    N --> LN["LayerNorm<br/>沿 C 维度"]
    N --> IN["InstanceNorm<br/>沿 H,W 维度<br/>(每个样本每个通道)"]
    N --> GN["GroupNorm<br/>沿 C/G 组内 + H,W"]
    N --> RMS["RMSNorm<br/>LayerNorm 去均值版"]

    BN --> BN_use["CNN 图像分类"]
    LN --> LN_use["Transformer / RNN"]
    IN --> IN_use["风格迁移 GAN"]
    GN --> GN_use["小 batch CNN / 检测分割"]
    RMS --> RMS_use["LLaMA / 大语言模型"]

    style BN fill:#e1f5fe
    style LN fill:#fff3e0
    style IN fill:#fce4ec
    style GN fill:#e8f5e9
    style RMS fill:#f3e5f5
```

### 7.2 GroupNorm（组归一化）

将通道分成 $G$ 组，每组内沿 $(C/G, H, W)$ 维度计算统计量。

- **不依赖 batch size**，适合检测/分割等 batch size 受限的场景
- 当 $G=1$ 时退化为 LayerNorm，当 $G=C$ 时退化为 InstanceNorm
- 常见于目标检测（如 Mask R-CNN）中替换 BatchNorm

```python
import torch.nn as nn
gn = nn.GroupNorm(num_groups=32, num_channels=64)
```

### 7.3 InstanceNorm（实例归一化）

对每个样本的每个通道独立归一化，沿 $(H, W)$ 维度统计。

- 完全不依赖 batch，每个样本独立处理
- 主要用于**风格迁移**（Style Transfer），因为它能去除每个样本的对比度/风格信息
- 在图像生成任务中比 BatchNorm 更有效

```python
import torch.nn as nn
in_norm = nn.InstanceNorm2d(num_features=64)
```

### 7.4 RMSNorm（Root Mean Square Normalization）

RMSNorm 是 LayerNorm 的简化版本，只做缩放归一化，**不减均值**：

$$
\hat{x}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i
$$

- 计算更快（省去均值计算）
- 效果与 LayerNorm 接近，在大模型中被广泛采用
- **LLaMA 系列**、GPT-NeoX 等大语言模型使用 RMSNorm 替代 LayerNorm

> [!note] 选择指南
> | 场景 | 推荐归一化方法 |
> |------|--------------|
> | CNN 图像分类（batch 大） | BatchNorm2d |
> | CNN 检测/分割（batch 小） | GroupNorm |
> | 风格迁移 / 图像生成 | InstanceNorm |
> | Transformer / RNN | LayerNorm |
> | 大语言模型 (LLaMA) | RMSNorm |

---

## 8. PyTorch 代码实现

### 8.1 手动实现 BatchNorm

以下手动实现 BatchNorm2d 的前向传播，帮助理解内部原理：

```python
import torch
import torch.nn as nn


class ManualBatchNorm2d(nn.Module):
    """手动实现 BatchNorm2d，仅用于教学理解"""

    def __init__(self, num_features: int, eps: float = 1e-5,
                 momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum

        # 可学习参数：缩放 gamma 和平移 beta
        self.weight = nn.Parameter(torch.ones(num_features))   # gamma
        self.bias = nn.Parameter(torch.zeros(num_features))    # beta

        # 非学习参数：running 统计量
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 形状: (N, C, H, W)
        if self.training:
            # 训练模式：沿 N, H, W 维度计算 batch 统计量
            # keepdim=True 方便后续广播
            mean = x.mean(dim=(0, 2, 3))           # 形状: (C,)
            var = x.var(dim=(0, 2, 3), unbiased=False)  # 形状: (C,)

            # 更新 running 统计量 (EMA)
            with torch.no_grad():
                self.running_mean = (
                    (1 - self.momentum) * self.running_mean
                    + self.momentum * mean
                )
                self.running_var = (
                    (1 - self.momentum) * self.running_var
                    + self.momentum * var
                )
        else:
            # 推理模式：使用 running 统计量
            mean = self.running_mean
            var = self.running_var

        # 标准化：需要将 (C,) 广播到 (1, C, 1, 1)
        mean = mean.view(1, -1, 1, 1)
        var = var.view(1, -1, 1, 1)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)

        # 缩放与平移
        gamma = self.weight.view(1, -1, 1, 1)
        beta = self.bias.view(1, -1, 1, 1)
        out = gamma * x_hat + beta

        return out
```

### 8.2 使用 nn.BatchNorm2d

实际项目中直接使用 PyTorch 内置模块：

```python
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """带有 BatchNorm 的简单 CNN 示例"""

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # 卷积块 1: Conv -> BN -> ReLU -> Pool
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        # 卷积块 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        # 全连接层（后接 BatchNorm1d）
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)       # 展平
        x = self.relu3(self.bn3(self.fc1(x)))
        x = self.fc2(x)
        return x


model = SimpleCNN(num_classes=10)
print(model)
```

### 8.3 训练 / 推理切换完整示例

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# 假设已有 model, train_loader, test_loader, criterion, optimizer

# ========== 训练阶段 ==========
model.train()  # 关键：切换到训练模式
for epoch in range(num_epochs):
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        # BN 在此自动使用 batch 统计量并更新 running_mean/var

# ========== 验证阶段 ==========
model.eval()   # 关键：切换到推理模式
correct = 0
total = 0
with torch.no_grad():  # 不计算梯度，节省内存
    for inputs, labels in test_loader:
        outputs = model(inputs)
        # BN 在此自动使用 running_mean/var
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")

# ========== 保存与加载 ==========
# 保存模型（包含 BN 的 running 统计量）
torch.save(model.state_dict(), 'model.pth')

# 加载模型后，推理前务必切换到 eval
model.load_state_dict(torch.load('model.pth'))
model.eval()  # 不要忘记！
```

> [!warning] 加载预训练模型后
> 加载 `state_dict` 后，如果直接用于推理，**必须调用 `model.eval()`**。否则 BN 会以训练模式运行，使用当前 batch 统计量（可能只有 1 个样本），导致结果错误。

---

## 9. BN 的超参数选择

### 9.1 Batch Size 的影响

Batch size 是影响 BN 效果最关键的超参数：

| Batch Size | BN 效果 | 问题 |
|-----------|---------|------|
| 1 | 失效 | 无法计算有意义的统计量 |
| 2-8 | 较差 | 统计量噪声大，训练不稳定 |
| 16-32 | 一般 | 可用但非最优 |
| 64-128 | 良好 | 常用范围 |
| 256+ | 优秀 | 统计量更准确，但显存占用大 |

> [!tip] 小 batch 的替代方案
> 如果显存限制导致 batch size 很小（如检测/分割任务）：
> - 使用 **GroupNorm** 替代 BatchNorm
> - 使用 **SyncBN**（跨 GPU 同步 BN），等效增大 batch size
> - 适当增大 momentum 让 running 统计量更平滑

### 9.2 Momentum 参数

`momentum` 控制 running 统计量的更新速度（PyTorch 默认 0.1）：

$$
\text{running} = (1 - \text{momentum}) \cdot \text{running} + \text{momentum} \cdot \text{batch}
$$

| Momentum 值 | 更新速度 | 特点 | 适用场景 |
|------------|---------|------|---------|
| 0.01-0.05 | 慢 | 平滑，对短期波动不敏感 | 大数据集、稳定训练 |
| 0.1（默认） | 中 | 平衡 | 通用 |
| 0.2-0.3 | 快 | 对当前 batch 敏感 | 小数据集、快速适应 |

### 9.3 Epsilon 参数

`eps` 是为防止除零而加的小常数（PyTorch 默认 $10^{-5}$）：

| Epsilon 值 | 效果 | 适用场景 |
|-----------|------|---------|
| 1e-5（默认） | 精度优先 | 通用 |
| 1e-3 | 稳定性优先 | 半精度训练（FP16） |
| 1e-4 | 折中 | 大模型 |

> [!note] FP16 训练注意
> 在混合精度训练（AMP）中，过小的 eps 可能导致数值溢出。建议将 eps 设为 `1e-3` 或使用 `1e-4` 以保证稳定性。

### 9.4 超参数选择总结

```python
# 常见配置
nn.BatchNorm2d(
    num_features=64,
    eps=1e-5,        # 默认，FP32 训练
    momentum=0.1,    # 默认
    affine=True,     # 是否使用 gamma, beta（默认 True）
    track_running_stats=True  # 是否维护 running 统计量（默认 True）
)
```

---

## 10. 常见陷阱与解决方案

| 陷阱 | 现象 | 原因 | 解决方案 |
|------|------|------|---------|
| 忘记切 eval | 验证结果不稳定，每次结果不同 | BN 用 batch 统计量而非 running | 测试前调用 `model.eval()` |
| Batch size = 1 | 训练崩溃或 BN 报错 | 无法计算 batch 方差 | 用 GroupNorm 或增大 batch |
| 加载模型后未 eval | 推理结果错误 | BN 处于训练模式 | `model.load_state_dict()` 后加 `model.eval()` |
| BN 与 Dropout 叠加 | 过度正则化，欠拟合 | 两者正则化叠加 | 使用 BN 后减少/去掉 Dropout |
| BN 放在激活函数之后 | 效果不如预期 | ReLU 后负值变 0，分布被截断 | BN 放在 Conv 和 ReLU **之间** |
| Running 统计量未初始化 | 首次推理结果异常 | running_mean=0, running_var=1 | 先在训练模式跑几轮再推理 |
| SyncBN 未同步 | 多卡训练 BN 效果差 | 各卡独立计算 batch | 使用 `nn.SyncBatchNorm` |
| 小数据集 momentum 过大 | running 统计漂移 | 少量 batch 更新过快 | 降低 momentum（如 0.01） |
| BN 层被冻结仍训练 | 冻结后统计量不更新 | `requires_grad=False` 只冻结梯度 | 用 `eval()` 冻结 BN 行为 |
| 梯度消失（深层网络） | 训练停滞 | 未配合残差连接 | BN + Residual 一起使用 |

> [!danger] Batch size = 1 的致命问题
> 当 batch_size=1 时：
> - $\mu_B = x$（均值就是样本本身）
> - $\sigma_B^2 = 0$（方差为 0）
> - 标准化后所有值变为 0（仅有 eps 撑着）
>
> 这会导致 BN **完全失效**。解决方案：
> 1. 增大 batch size（至少 8）
> 2. 使用 GroupNorm / LayerNorm（不依赖 batch）
> 3. 使用 SyncBN 跨 GPU 同步

> [!example] BN 的正确放置位置
> 推荐顺序：**Conv → BN → ReLU**
>
> ```python
> # 正确：BN 在卷积和激活之间
> x = self.relu(self.bn(self.conv(x)))
>
> # 不推荐：BN 在激活之后
> x = self.bn(self.relu(self.conv(x)))  # ReLU 截断分布，BN 效果打折
> ```
>
> 原始论文也推荐 Conv → BN → ReLU 的顺序。不过在某些网络（如 ResNetV2）中也有 Pre-Activation 结构（BN → ReLU → Conv），需根据具体架构选择。

---

## 11. 关键概念速查表

| 概念 | 说明 |
|------|------|
| 内部协变量偏移 (ICS) | 深层网络中各层输入分布随训练变化的现象 |
| BatchNorm (BN) | 对 mini-batch 数据做标准化 + 仿射变换 |
| 标准化 | $(x - \mu) / \sqrt{\sigma^2 + \epsilon}$ |
| 仿射变换 | $y = \gamma \hat{x} + \beta$，恢复表达能力 |
| $\gamma$ (weight) | 可学习的缩放因子，控制输出方差 |
| $\beta$ (bias) | 可学习的平移因子，控制输出均值 |
| running_mean | 训练时 EMA 累积的均值，推理时使用 |
| running_var | 训练时 EMA 累积的方差，推理时使用 |
| momentum | EMA 更新系数，控制 running 更新速度 |
| eps | 防除零小常数，默认 1e-5 |
| model.train() | 训练模式，BN 用 batch 统计量 |
| model.eval() | 推理模式，BN 用 running 统计量 |
| BatchNorm1d | 用于全连接层，输入 (N, C) |
| BatchNorm2d | 用于卷积层，输入 (N, C, H, W) |
| LayerNorm | 沿特征维度归一化，不依赖 batch |
| GroupNorm | 分组归一化，适合小 batch |
| InstanceNorm | 每样本每通道独立，用于风格迁移 |
| RMSNorm | LayerNorm 去均值版，用于 LLaMA |
| SyncBN | 跨 GPU 同步 BN，等效大 batch |
| BN 正则化 | mini-batch 噪声带来的隐式正则化 |

---

## 12. BN 计算维度速查

| 方法 | 输入形状 | 统计维度 | 参数形状 | 是否依赖 batch |
|------|---------|---------|---------|--------------|
| BatchNorm1d | (N, C) | N | (C,) | 是 |
| BatchNorm1d | (N, C, L) | N, L | (C,) | 是 |
| BatchNorm2d | (N, C, H, W) | N, H, W | (C,) | 是 |
| BatchNorm3d | (N, C, D, H, W) | N, D, H, W | (C,) | 是 |
| LayerNorm | (N, *) | 最后 d 维 | (d,) | 否 |
| GroupNorm | (N, C, *) | C/G, * | (C,) | 否 |
| InstanceNorm2d | (N, C, H, W) | H, W | (C,) | 否 |

---

## 13. 下一步学习

> [!success] 学习路径
> 掌握 BatchNorm 后，建议按以下顺序继续深入学习：

1. **[[CNN完整流程详解]]** — 在完整 CNN 流程中实战 BatchNorm2d 的应用，理解 Conv → BN → ReLU 的协作
2. **[[MLP-DNN完整流程详解]]** — 在全连接网络中使用 BatchNorm1d，对比有/无 BN 的训练效果
3. **[[过拟合与正则化]]** — 深入理解 BN 的正则化机制，学习 Dropout、L2 等正则化方法的对比
4. **[[Transformer完整流程详解]]** — 学习 LayerNorm 在 Transformer 中的具体应用，理解为什么选择 LN 而非 BN

---

> [!quote] 总结
> BatchNorm 是深度学习工程实践中最重要的技术之一。它通过标准化每一层的输入分布，解决了内部协变量偏移问题，允许使用更大的学习率、加速收敛，并带来隐式正则化。理解 BN 的训练/推理模式差异、batch size 的影响、以及与 LayerNorm 的区别，是构建稳定高效深度学习模型的基础。
>
> 记住核心类比：**BN 就像定期校准运镜小车的传感器**——用 $\gamma/\beta$ 微调灵敏度，用 running_mean/var 保存长期记忆的校准基准，让每一层都能在稳定的输入分布上高效学习。
