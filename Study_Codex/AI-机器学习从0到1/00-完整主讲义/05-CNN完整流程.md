---
title: CNN 完整流程：从一张像素图到训练、推理与 ResNet
aliases: [CNN完整流程详解, CNN完整讲义, 卷积神经网络完整流程]
tags: [ai课程/cnn, ai课程/计算机视觉, ai课程/shape, 主讲义]
status: active
created: 2026-08-12
updated: 2026-08-14
---

# CNN 完整流程：从一张像素图到训练、推理与 ResNet

> [!abstract] 这一章要真正完成什么
> 不从抽象名词开始。我们先造一个任何电脑都能运行的小任务：让 CNN 判断一张 $8\times8$ 灰度图里是**横线**还是**竖线**。
>
> 你会亲眼看到：
>
> 1. 一张图片在程序里到底是什么；
> 2. 一个卷积核怎样在像素上滑动；
> 3. 每一层的输入、输出和参数量怎样变化；
> 4. logits、Softmax、交叉熵和梯度怎样连接起来；
> 5. 怎样完成数据生成、训练、验证、保存、重新加载和单图推理；
> 6. 最后怎样把同一套思路升级到 RGB 图片、ResNet、迁移学习、检测和分割。

前置知识：[[AI-机器学习从0到1/00-完整主讲义/04-神经网络完整流程|神经网络完整流程]]。

---

## 0. 先看全流程，不要先背术语

我们的任务只有两个类别：

| 标签 | 类别 | 图片特征 |
|---:|---|---|
| 0 | horizontal | 某一行大部分像素很亮 |
| 1 | vertical | 某一列大部分像素很亮 |

一次完整训练经历下面这条链：

```text
生成带噪声的 8×8 图片和标签
        ↓
DataLoader 组成一个 batch：[64, 1, 8, 8]
        ↓
Conv1：寻找 4 种局部模式       → [64, 4, 8, 8]
        ↓
ReLU：保留正响应               → [64, 4, 8, 8]
        ↓
MaxPool：压缩空间尺寸           → [64, 4, 4, 4]
        ↓
Conv2：组合成 8 种更高级模式    → [64, 8, 4, 4]
        ↓
Global Average Pooling          → [64, 8, 1, 1]
        ↓
Flatten                         → [64, 8]
        ↓
Linear                          → logits [64, 2]
        ↓
CrossEntropy(logits, labels)    → 一个标量 Loss
        ↓
loss.backward() 反向传播梯度
        ↓
optimizer.step() 更新卷积核和分类器
```

> [!important] 先抓住一句话
> CNN 不是一套神秘规则。它只是用许多可学习的小矩阵在图片上扫描，把简单的局部模式逐层组合成更有用的特征，最后依据这些特征分类。

---

## 1. 图片进入 CNN 后到底是什么

### 1.1 灰度图就是一个数字矩阵

一张 $8\times8$ 灰度图有 64 个像素。若把像素缩放到 $[0,1]$：

- 0 表示黑；
- 1 表示白；
- 0.5 表示中等亮度。

下面是本章程序实际生成的一张“竖线”图片，亮线在第 7 列，同时加入了少量噪声：

```text
[[0.09, 0.00, 0.00, 0.00, 0.00, 0.10, 1.00, 0.00],
 [0.00, 0.07, 0.03, 0.00, 0.26, 0.00, 1.00, 0.11],
 [0.00, 0.00, 0.00, 0.04, 0.02, 0.21, 1.00, 0.00],
 [0.00, 0.00, 0.02, 0.00, 0.04, 0.29, 0.85, 0.00],
 [0.00, 0.00, 0.10, 0.00, 0.17, 0.00, 0.79, 0.07],
 [0.23, 0.02, 0.00, 0.00, 0.00, 0.23, 0.81, 0.14],
 [0.00, 0.12, 0.06, 0.35, 0.29, 0.00, 1.00, 0.00],
 [0.00, 0.28, 0.00, 0.00, 0.00, 0.00, 0.89, 0.00]]
```

人一眼就能发现第 7 列持续很亮。CNN 的目标，是通过训练自己学会提取这种规律。

### 1.2 为什么代码里不是 `[8, 8]`

PyTorch 的卷积层默认使用 NCHW 排列：

$$
X:[B,C,H,W]
$$

| 字母 | 含义 | 本章单图 | 本章 batch |
|---|---|---:|---:|
| $B$ | batch size，一批图片数量 | 1 | 64 |
| $C$ | channel，通道数 | 1 | 1 |
| $H$ | height，高度 | 8 | 8 |
| $W$ | width，宽度 | 8 | 8 |

所以：

- 数据集取出的一张图：`[1, 8, 8]`；
- 加入 batch 维度后：`[1, 1, 8, 8]`；
- 64 张图组成一批：`[64, 1, 8, 8]`。

彩色图片只是通道数变成 3：

```text
灰度单图：[1, H, W]
RGB 单图：[3, H, W]
RGB 批次：[B, 3, H, W]
```

> [!warning] 最常见的维度错误
> 有些图像库返回 NHWC，即 `[B,H,W,C]`。直接送进 `nn.Conv2d` 会把高度误当成通道。进入模型前先打印 `images.shape`，不要靠猜。

---

## 2. 为什么不直接用全连接网络

假设输入是 $224\times224$ RGB 图片，第一层全连接层有 1,000 个神经元：

$$
224\times224\times3\times1000=150{,}528{,}000
$$

仅权重就超过 1.5 亿个，而且全连接层没有内置“相邻像素更相关”的假设。

若用 64 个 $3\times3$ 卷积核处理 RGB 图，参数量是：

$$
64\times(3\times3\times3+1)=1{,}792
$$

差异来自 CNN 的两个核心设计：

1. **局部连接**：一个神经元先观察附近的小区域，不必一次看完整张图；
2. **权重共享**：同一个卷积核扫描整张图，在左上角和右下角寻找的是同一种模式。

这带来一个非常实用的能力：某条边无论出现在图片哪里，同一个检测器都能发现它。

---

## 3. 手算一次卷积：CNN 怎样发现横线

### 3.1 先设计一个人造卷积核

暂时不让模型学习，先由我们写一个“横线检测器”：

$$
K=
\begin{bmatrix}
-1&-1&-1\\
2&2&2\\
-1&-1&-1
\end{bmatrix}
$$

它的直觉是：

- 中间一行如果很亮，得到正分；
- 上下两行如果也很亮，会抵消这个分数；
- 因此它偏爱“中间亮、上下暗”的横向结构。

### 3.2 对横线局部区域计算

取一个 $3\times3$ 横线区域：

$$
P_h=
\begin{bmatrix}
0&0&0\\
1&1&1\\
0&0&0
\end{bmatrix}
$$

逐元素相乘再求和：

$$
\begin{aligned}
K\odot P_h
&=(-1\times0)+(-1\times0)+(-1\times0)\\
&\quad +(2\times1)+(2\times1)+(2\times1)\\
&\quad +(-1\times0)+(-1\times0)+(-1\times0)\\
&=6
\end{aligned}
$$

响应 6 很强。

### 3.3 对竖线局部区域计算

再看竖线：

$$
P_v=
\begin{bmatrix}
0&1&0\\
0&1&0\\
0&1&0
\end{bmatrix}
$$

$$
K\odot P_v=(-1)+2+(-1)=0
$$

同一个卷积核对横线响应 6，对竖线响应 0。方向信息就这样被分离出来了。

> [!note] 名称上的小细节
> 严格数学卷积会先翻转卷积核；PyTorch 的 `Conv2d` 实际做互相关，不翻转卷积核。深度学习领域仍习惯把它称为卷积。理解模型时知道这一点即可。

### 3.4 不只算一个位置：卷积核会滑完整张图

输入是一张 $5\times5$ 横线图：

$$
X=
\begin{bmatrix}
0&0&0&0&0\\
0&0&0&0&0\\
1&1&1&1&1\\
0&0&0&0&0\\
0&0&0&0&0
\end{bmatrix}
$$

使用 $3\times3$ 卷积核、不填充、步长为 1。核能在水平方向放 3 次、垂直方向放 3 次，所以输出是 $3\times3$：

$$
Y=
\begin{bmatrix}
-3&-3&-3\\
6&6&6\\
-3&-3&-3
\end{bmatrix}
$$

第一行输出为什么是 -3？对应窗口的横线落在卷积核最后一行，权重都是 -1。第二行输出为什么是 6？横线恰好落在核的中间一行。

经过 ReLU：

$$
\operatorname{ReLU}(Y)=
\begin{bmatrix}
0&0&0\\
6&6&6\\
0&0&0
\end{bmatrix}
$$

负响应被截成 0，只留下“这里很像横线”的位置。

> [!important] 训练到底学习什么
> 上面的 $K$ 是人手写的。真实 CNN 会随机初始化许多卷积核，再通过 Loss 的梯度自动调整每个数字。有的核逐渐响应横边，有的响应竖边、拐角、纹理；深层卷积再把这些简单响应组合起来。

---

## 4. 卷积层的三个维度问题

### 4.1 输出的高度和宽度

单个空间维度的通用公式是：

$$
H_{out}=\left\lfloor
\frac{H_{in}+2P-D(K-1)-1}{S}+1
\right\rfloor
$$

其中：

| 符号 | 含义 |
|---|---|
| $K$ | kernel size，卷积核大小 |
| $S$ | stride，每次移动几格 |
| $P$ | padding，边缘补几圈 |
| $D$ | dilation，卷积核元素间隔，通常为 1 |

本章第一层：$H_{in}=8,K=3,S=1,P=1,D=1$。

$$
H_{out}=\frac{8+2-2-1}{1}+1=8
$$

宽度同样是 8，所以空间尺寸保持不变。

常见组合：

| 操作 | 输入 | 设置 | 输出 |
|---|---|---|---|
| 保持尺寸卷积 | $32\times32$ | $K=3,S=1,P=1$ | $32\times32$ |
| 下采样卷积 | $32\times32$ | $K=3,S=2,P=1$ | $16\times16$ |
| 有效卷积 | $32\times32$ | $K=3,S=1,P=0$ | $30\times30$ |
| 最大池化 | $32\times32$ | $K=2,S=2$ | $16\times16$ |

### 4.2 输入通道怎样参与计算

对 RGB 图片，一个卷积核不能只看红色通道。产生第 $o$ 个输出通道时，它会同时读取全部输入通道：

$$
z_{o,i,j}=b_o+\sum_{c=1}^{C_{in}}\sum_u\sum_v
W_{o,c,u,v}X_{c,i+u,j+v}
$$

`Conv2d(3, 16, 3)` 的权重 Shape 是：

```text
[输出通道数, 输入通道数, 核高, 核宽]
[16, 3, 3, 3]
```

一个输出通道由一组覆盖 RGB 三个通道的权重产生；16 组不同权重会产生 16 张特征图。

用最简单的 $1\times1$ 卷积举例。某像素 RGB 是 $[0.8,0.2,0.1]$，权重是 $[1,-0.5,0.25]$，偏置为 0.1：

$$
z=0.8\times1+0.2\times(-0.5)+0.1\times0.25+0.1=0.825
$$

它不是分别输出三张图，而是先融合三个通道，得到一个输出值。

### 4.3 参数量怎样计算

标准二维卷积参数量：

$$
C_{out}\times(C_{in}\times K_h\times K_w+1)
$$

最后的 1 是每个输出通道的 bias。若 `bias=False`，就去掉它。

注意：参数量与图片的 $H,W$ 无关。这正是权重共享的结果。同一个核扫描 8×8 或 800×800 图片，核本身的参数数目不变，变化的是计算量和中间激活占用。

---

## 5. 本章 TinyLineCNN：逐层输入输出

模型结构：

```python
class TinyLineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.pool(x)
        x = self.relu2(self.conv2(x))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

### 5.1 单张图片的 Shape 追踪

| 步骤 | 层 | 输入 | 输出 | 发生了什么 |
|---:|---|---|---|---|
| 0 | Input | — | `[1,1,8,8]` | 1 张、1 通道、8×8 |
| 1 | Conv1 | `[1,1,8,8]` | `[1,4,8,8]` | 4 个核生成 4 张特征图 |
| 2 | ReLU | `[1,4,8,8]` | `[1,4,8,8]` | Shape 不变，负数变 0 |
| 3 | MaxPool2d(2) | `[1,4,8,8]` | `[1,4,4,4]` | 每个 2×2 区域取最大值 |
| 4 | Conv2 | `[1,4,4,4]` | `[1,8,4,4]` | 融合 4 个通道，得到 8 个通道 |
| 5 | ReLU | `[1,8,4,4]` | `[1,8,4,4]` | Shape 不变 |
| 6 | AdaptiveAvgPool | `[1,8,4,4]` | `[1,8,1,1]` | 每张特征图平均成一个数 |
| 7 | Flatten | `[1,8,1,1]` | `[1,8]` | 只展平通道后的 3 个维度 |
| 8 | Linear | `[1,8]` | `[1,2]` | 两个类别的 logits |

batch size 为 64 时，所有表格中的第一个 1 换成 64，其他维度不变。

### 5.2 每层参数量

| 层 | 计算 | 参数量 |
|---|---:|---:|
| Conv1 | $4\times(1\times3\times3+1)$ | 40 |
| Conv2 | $8\times(4\times3\times3+1)$ | 296 |
| Linear | $2\times(8+1)$ | 18 |
| ReLU / Pool / GAP | 无可学习权重 | 0 |
| **总计** | $40+296+18$ | **354** |

这 354 个数字一开始近似随机。训练就是逐步把它们调到能区分横线和竖线的位置。

### 5.3 为什么用 Global Average Pooling

GAP 对每个通道的 $4\times4=16$ 个位置取平均：

$$
h_c=\frac{1}{16}\sum_{i=1}^{4}\sum_{j=1}^{4}X_{c,i,j}
$$

于是 `[B,8,4,4]` 变成 `[B,8]`。它回答的问题是：“第 $c$ 种特征在整张图片上平均有多强？”

如果直接把 `[B,8,4,4]` 展平成 `[B,128]` 再分类，Linear 参数会更多，也会更依赖特征出现的精确位置。GAP 更紧凑，并提供一定的位置鲁棒性。

---

## 6. 从数据到模型：完整可运行代码

下面不是伪代码。它不下载任何数据，复制为 `train_line_cnn.py` 即可在 CPU 上运行。

### 6.1 导入、随机种子和数据集

```python
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# 固定随机性，让本例容易复现。
torch.manual_seed(42)
random.seed(42)
torch.use_deterministic_algorithms(True)


class LineDataset(Dataset):
    """生成带噪声的 8×8 横线/竖线灰度图。"""

    def __init__(self, n, seed, noise_std=0.15):
        generator = torch.Generator().manual_seed(seed)

        # 0=横线，1=竖线
        self.labels = torch.randint(
            low=0,
            high=2,
            size=(n,),
            generator=generator,
        )

        # 避开最外侧一圈，让线的位置在 1~6 之间随机变化。
        positions = torch.randint(
            low=1,
            high=7,
            size=(n,),
            generator=generator,
        )

        self.images = torch.zeros(n, 1, 8, 8)

        for i, (label, position) in enumerate(
            zip(self.labels.tolist(), positions.tolist())
        ):
            if label == 0:
                self.images[i, 0, position, :] = 1.0
            else:
                self.images[i, 0, :, position] = 1.0

        # 加噪声，避免任务退化成死记完全相同的模板。
        noise = noise_std * torch.randn(
            self.images.shape,
            generator=generator,
        )
        self.images = (self.images + noise).clamp(0.0, 1.0)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]       # [1, 8, 8], float32
        label = self.labels[index]       # 标量, int64
        return image, label
```

`Dataset` 负责回答两件事：

- 总共有多少个样本：`__len__`；
- 给定索引后返回什么：`__getitem__`。

`CrossEntropyLoss` 要求类别标签为整数 `torch.long`，不是 one-hot；`torch.randint` 默认产生的正好是 `int64`。

### 6.2 严格分开训练、验证和测试集

```python
train_set = LineDataset(2000, seed=1)
val_set = LineDataset(400, seed=2)
test_set = LineDataset(400, seed=3)

train_loader = DataLoader(
    train_set,
    batch_size=64,
    shuffle=True,
    generator=torch.Generator().manual_seed(10),
)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False)
```

三份数据使用不同随机种子，所以不是同一批图片的复制。

| 数据 | 用途 | 是否参与参数选择 |
|---|---|---|
| train | 计算梯度、更新参数 | 是 |
| validation | 选择 epoch、超参数、模型版本 | 间接参与 |
| test | 最终一次无偏评估 | 否 |

> [!warning] 测试集不是“更大的验证集”
> 如果每改一次模型都看测试准确率，测试集也会被你间接拟合。开发期间看验证集；方案冻结后才看测试集。

### 6.3 定义模型

```python
class TinyLineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(8, 2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.gap(x)
        x = torch.flatten(x, start_dim=1)
        logits = self.classifier(x)
        return logits


model = TinyLineCNN()
parameter_count = sum(p.numel() for p in model.parameters())
print("trainable parameters:", parameter_count)
```

`forward` 返回 logits，不要在模型末尾手动加 Softmax。原因见第 8 节。

### 6.4 让程序自动打印每层 Shape

```python
def trace_shapes(model, image):
    x = image.unsqueeze(0)  # [1,8,8] -> [1,1,8,8]
    print("input:     ", tuple(x.shape))

    x = model.conv1(x)
    print("conv1:     ", tuple(x.shape))

    x = model.relu1(x)
    print("relu1:     ", tuple(x.shape))

    x = model.pool(x)
    print("pool:      ", tuple(x.shape))

    x = model.conv2(x)
    print("conv2:     ", tuple(x.shape))

    x = model.relu2(x)
    print("relu2:     ", tuple(x.shape))

    x = model.gap(x)
    print("gap:       ", tuple(x.shape))

    x = torch.flatten(x, 1)
    print("flatten:   ", tuple(x.shape))

    x = model.classifier(x)
    print("logits:    ", tuple(x.shape))


trace_shapes(model, train_set[0][0])
```

实际输出：

```text
input:      (1, 1, 8, 8)
conv1:      (1, 4, 8, 8)
relu1:      (1, 4, 8, 8)
pool:       (1, 4, 4, 4)
conv2:      (1, 8, 4, 4)
relu2:      (1, 8, 4, 4)
gap:        (1, 8, 1, 1)
flatten:    (1, 8)
logits:     (1, 2)
```

> [!tip] 调 Shape 错误的原则
> 不要盯着报错反复猜。在 `forward` 的关键层后打印 Shape，找到“第一次与预期不同”的那一层；错误通常就在那里。

### 6.5 训练和评估函数

```python
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1. 前向传播
        logits = model(images)
        loss = loss_fn(logits, labels)

        # 2. 清掉上一批留下的梯度
        optimizer.zero_grad()

        # 3. 反向传播：计算每个参数的梯度
        loss.backward()

        # 4. 参数更新
        optimizer.step()

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size

    return loss_sum / sample_count, correct / sample_count


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = loss_fn(logits, labels)

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += batch_size

    return loss_sum / sample_count, correct / sample_count
```

注意训练和评估的三处区别：

| 训练 | 评估 |
|---|---|
| `model.train()` | `model.eval()` |
| 记录计算图并求梯度 | `torch.inference_mode()` 不记录梯度 |
| `optimizer.step()` 更新参数 | 不更新参数 |

### 6.6 主训练循环、保存最佳模型

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

artifact_dir = Path("artifacts")
artifact_dir.mkdir(exist_ok=True)
checkpoint_path = artifact_dir / "best_line_cnn.pt"

best_val_loss = float("inf")

for epoch in range(1, 9):
    train_loss, train_acc = train_one_epoch(
        model, train_loader, optimizer, loss_fn, device
    )
    val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)

    print(
        f"epoch={epoch:02d} "
        f"train_loss={train_loss:.4f} "
        f"train_acc={train_acc:.3f} "
        f"val_loss={val_loss:.4f} "
        f"val_acc={val_acc:.3f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(
            {
                "model_state": model.state_dict(),
                "class_names": ["horizontal", "vertical"],
                "image_size": [8, 8],
            },
            checkpoint_path,
        )
```

本章在 CPU 上实际运行时，核心结果如下。不同版本和硬件末位小数可能略有区别：

```text
trainable parameters: 354
epoch=01 train_loss=0.5682 train_acc=0.741 val_loss=0.2047 val_acc=1.000
epoch=02 train_loss=0.0400 train_acc=1.000 val_loss=0.0012 val_acc=1.000
epoch=03 train_loss=0.0007 train_acc=1.000 val_loss=0.0005 val_acc=1.000
epoch=04 train_loss=0.0004 train_acc=1.000 val_loss=0.0003 val_acc=1.000
epoch=05 train_loss=0.0003 train_acc=1.000 val_loss=0.0003 val_acc=1.000
epoch=06 train_loss=0.0003 train_acc=1.000 val_loss=0.0002 val_acc=1.000
epoch=07 train_loss=0.0002 train_acc=1.000 val_loss=0.0002 val_acc=1.000
epoch=08 train_loss=0.0002 train_acc=1.000 val_loss=0.0001 val_acc=1.000
```

第一轮已经 100% 准确，不表示第一轮已经完全学好。验证 Loss 从 0.2047 继续降到 0.0001，说明模型给正确类别的置信度仍在提升。

### 6.7 重新加载、测试和单图推理

```python
# 建立一个全新的模型对象，证明预测依赖保存的参数，而不是旧对象。
loaded_model = TinyLineCNN().to(device)
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True,
)
loaded_model.load_state_dict(checkpoint["model_state"])
loaded_model.eval()

test_loss, test_acc = evaluate(
    loaded_model, test_loader, loss_fn, device
)
print(f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}")


@torch.inference_mode()
def predict_one(model, image, class_names, device):
    # Dataset 给出 [C,H,W]；模型需要 [B,C,H,W]。
    batch = image.unsqueeze(0).to(device)
    logits = model(batch)
    probabilities = logits.softmax(dim=1)[0]
    class_index = probabilities.argmax().item()

    return {
        "class_index": class_index,
        "class_name": class_names[class_index],
        "confidence": probabilities[class_index].item(),
        "probabilities": probabilities.cpu(),
    }


image, true_label = test_set[7]
result = predict_one(
    loaded_model,
    image,
    checkpoint["class_names"],
    device,
)

print("true label:", checkpoint["class_names"][true_label.item()])
print(result)
```

实际测试结果：

```text
test_loss=0.0002 test_acc=1.000
true label: vertical
predicted class: vertical
probabilities: [0.0000, 1.0000]
```

这才是一条完整的最小闭环：不是“模型能训练”就结束，而是训练、验证、保存、全新对象加载、测试、单样本推理全部走通。

---

## 7. 一次 batch 在训练循环里究竟发生什么

假设 `batch_size=64`。

### 7.1 DataLoader 组装 batch

```python
images, labels = next(iter(train_loader))
print(images.shape)  # [64, 1, 8, 8]
print(labels.shape)  # [64]
```

`labels[i]` 就是 `images[i]` 的正确类别，二者的第 0 维必须一一对应。

### 7.2 前向传播

```python
logits = model(images)
```

输出 `[64,2]`。第 $i$ 行是第 $i$ 张图的两个原始分数：

```text
logits[i] = [横线分数, 竖线分数]
```

logit 可以是负数，也不要求和为 1。它只是分类器在归一化前的原始证据。

### 7.3 计算交叉熵

假设某张图标签是 0，模型给出：

$$
z=[2.0,0.5]
$$

Softmax 概率：

$$
p_0=\frac{e^{2.0}}{e^{2.0}+e^{0.5}}=0.8176
$$

$$
p_1=0.1824
$$

正确类别是 0，单样本交叉熵：

$$
L=-\log p_0=-\log 0.8176=0.2014
$$

若模型只给正确类别 0.1 的概率，Loss 会变成 $-\log0.1=2.3026$，惩罚明显更大。

PyTorch 中直接写：

```python
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(logits, labels)
```

> [!warning] 不要重复 Softmax
> `CrossEntropyLoss` 内部已经以数值更稳定的方式完成 LogSoftmax 和负对数似然。训练时传 logits；只有展示概率或设置业务阈值时才手动 `softmax`。

### 7.4 反向传播给出的信号

对 Softmax + 交叉熵，logits 的梯度有一个非常清楚的形式：

$$
\frac{\partial L}{\partial z}=p-y
$$

本例 one-hot 标签 $y=[1,0]$：

$$
\frac{\partial L}{\partial z}
=[0.8176,0.1824]-[1,0]
=[-0.1824,0.1824]
$$

- 正确类别 logit 的梯度为负；梯度下降会把它提高；
- 错误类别 logit 的梯度为正；梯度下降会把它降低。

若 GAP 后第一个特征 $h_1=0.7$，正确类别对应权重 $W_{0,1}$ 的梯度是：

$$
\frac{\partial L}{\partial W_{0,1}}
=\frac{\partial L}{\partial z_0}h_1
=-0.1824\times0.7=-0.12768
$$

学习率为 0.1 时：

$$
W_{0,1}^{new}=W_{0,1}^{old}-0.1\times(-0.12768)
=W_{0,1}^{old}+0.012768
$$

这个权重会增大，使同类特征下次更能提高“横线”分数。

梯度继续沿着下面的路径反传：

```text
Loss
 ← logits
 ← Linear 权重与 8 维特征
 ← GAP 的 4×4 特征图
 ← Conv2 的卷积核
 ← Pool / ReLU
 ← Conv1 的卷积核
```

一个卷积核在整张图片的许多位置重复使用，因此它的梯度会汇总所有使用位置的贡献。这就是“权重共享”在反向传播中的具体表现。

### 7.5 为什么每批都要 `zero_grad`

PyTorch 默认把新梯度累加到已有 `.grad` 中：

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

如果无意中漏掉 `zero_grad()`，当前 batch 的梯度会叠加过去 batch 的梯度，实际更新不再是你以为的算法。梯度累积训练是有意利用这个行为，但必须按计划缩放 Loss 并控制更新频率。

---

## 8. 卷积、ReLU、池化分别贡献了什么

### 8.1 卷积：寻找局部模式

浅层卷积常响应边缘、方向和颜色对比；深层卷积把浅层特征组合成纹理、局部部件和任务相关结构。

不要把“第一层一定是边，第二层一定是纹理”当硬性定律。这只是常见现象，最终取决于数据、任务和训练目标。

### 8.2 ReLU：引入非线性

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

没有非线性时，多层线性卷积叠在一起仍可合并成一个线性变换，无法表达复杂决策边界。ReLU 让网络能选择性保留正响应并形成分段线性函数。

### 8.3 MaxPool：保留局部最强响应

对一个 $2\times2$ 区域：

$$
\begin{bmatrix}
0.2&1.7\\
0.5&0.9
\end{bmatrix}
\xrightarrow{\operatorname{MaxPool}}1.7
$$

它同时完成：

- 空间下采样，降低后续计算量；
- 保留局部最强激活；
- 对小范围平移提供一定鲁棒性。

代价是丢失精确位置。分割、关键点等密集预测任务不能无节制地下采样。

### 8.4 平移等变与近似不变

若输入中的竖线向右移动，卷积产生的竖线响应通常也向右移动，这叫**平移等变**。

经过池化和 GAP 后，分类结果不再强烈依赖竖线的精确列位置，表现为一定程度的**平移不变**。

边界 padding、stride 和有限图像范围会破坏严格等变，所以不要把它理解为数学上无条件成立。

---

## 9. 感受野：深层神经元实际看多大区域

感受野是某个特征位置理论上受输入中多大区域影响。

从输入开始设：

- 感受野 $r_0=1$；
- 相邻特征在原图上的跳距 $j_0=1$。

经过核大小 $k$、步长 $s$ 的层：

$$
r_{new}=r_{old}+(k-1)j_{old}
$$

$$
j_{new}=j_{old}s
$$

TinyLineCNN 的局部部分：

| 层 | $k$ | $s$ | 感受野 $r$ | 跳距 $j$ |
|---|---:|---:|---:|---:|
| 输入 | — | — | 1 | 1 |
| Conv1 | 3 | 1 | $1+2\times1=3$ | 1 |
| MaxPool | 2 | 2 | $3+1\times1=4$ | 2 |
| Conv2 | 3 | 1 | $4+2\times2=8$ | 2 |

因此 Conv2 的一个位置理论上已经能受 $8\times8$ 输入区域影响。随后 GAP 再汇总所有空间位置。

> [!note] 理论感受野不等于有效感受野
> 理论上能影响不等于影响强度相同。实际网络中，中心区域往往贡献更强，训练数据和参数也会改变有效范围。

---

## 10. 看见模型学到了什么

### 10.1 查看第一层卷积核

第一层权重 Shape 是 `[4,1,3,3]`：4 个核，每个核读取 1 个输入通道，大小为 3×3。

```python
weights = loaded_model.conv1.weight.detach().cpu()
print(weights.shape)  # torch.Size([4, 1, 3, 3])

for index in range(4):
    print(f"kernel {index}")
    print(weights[index, 0].round(decimals=3))
```

观察重点不是要求每个核都长得像教科书边缘算子，而是比较：

- 不同核是否学出不同模式；
- 横线和竖线输入是否触发不同通道；
- 未训练模型与训练后模型的响应是否改变。

### 10.2 可视化第一层特征图

```python
import matplotlib.pyplot as plt

image, label = test_set[7]

loaded_model.eval()
with torch.inference_mode():
    feature_maps = loaded_model.relu1(
        loaded_model.conv1(image.unsqueeze(0).to(device))
    )[0].cpu()  # [4, 8, 8]

fig, axes = plt.subplots(1, 5, figsize=(12, 2.5))
axes[0].imshow(image[0], cmap="gray", vmin=0, vmax=1)
axes[0].set_title("input")

for channel in range(4):
    axes[channel + 1].imshow(feature_maps[channel], cmap="viridis")
    axes[channel + 1].set_title(f"feature {channel}")

for axis in axes:
    axis.axis("off")

plt.tight_layout()
plt.show()
```

这里看到的是激活图：亮的位置表示该通道在这个位置响应更强。它不是原图的“美化版本”，而是卷积核认为有用的局部证据。

### 10.3 一个非常重要的解释边界

特征图和 Grad-CAM 能帮助发现模型关注哪里，但它们不能单独证明因果关系。更可靠的检查包括：

- 遮挡某区域，看预测如何变化；
- 修改背景但保留主体；
- 修改主体但保留背景；
- 在分布外图片上测试；
- 检查模型是否把水印、边框或拍摄设备当捷径。

---

## 11. 从玩具任务升级到真实 RGB 图片

玩具任务的价值是把机制看清；真实项目还要处理文件、增强、类别映射和分布变化。

### 11.1 推荐的数据目录

```text
dataset/
├── train/
│   ├── cat/
│   └── dog/
├── val/
│   ├── cat/
│   └── dog/
└── test/
    ├── cat/
    └── dog/
```

`ImageFolder` 会按文件夹名建立类别索引。保存模型时必须同时保存 `class_to_idx`，否则线上可能把类别 0 解释错。

### 11.2 训练增强和验证预处理必须分开

```python
from torchvision import datasets, transforms

mean = (0.485, 0.456, 0.406)
std = (0.229, 0.224, 0.225)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_dataset = datasets.ImageFolder("dataset/train", train_transform)
val_dataset = datasets.ImageFolder("dataset/val", eval_transform)
test_dataset = datasets.ImageFolder("dataset/test", eval_transform)
```

`ToTensor()` 把常见 8-bit 像素从 $[0,255]$ 转到浮点 $[0,1]$，再执行逐通道标准化：

$$
x'_{c}=\frac{x_c-\mu_c}{\sigma_c}
$$

线上推理必须使用同样的 Resize、Crop、RGB 顺序和 Normalize。模型参数相同但预处理不同，等价于换了输入分布。

### 11.3 数据增强不是越多越好

增强必须保持标签语义。

以本章横线/竖线任务为例：

| 增强 | 标签是否保持 | 原因 |
|---|---|---|
| 小噪声 | 是 | 方向不变 |
| 水平翻转 | 是 | 横仍横、竖仍竖 |
| 垂直翻转 | 是 | 横仍横、竖仍竖 |
| 旋转 90° | **否** | 横线变竖线，类别被改变 |

这说明增强规则来自业务语义，不是从网上复制一串 transform。

### 11.4 先划分，再增强

正确顺序：

```text
原始样本按实体/用户/病人/视频划分 train、val、test
                         ↓
只对 train 在线随机增强
```

错误做法是先从同一张原图生成 20 个增强版本，再随机分到三份数据；这样近重复图片会跨集合泄漏，验证分数虚高。

---

## 12. BatchNorm：为什么训练和推理模式不同

真实 CNN 常采用：

```python
nn.Sequential(
    nn.Conv2d(32, 64, 3, padding=1, bias=False),
    nn.BatchNorm2d(64),
    nn.ReLU(),
)
```

训练时，BatchNorm 对每个通道使用当前 mini-batch 的统计量：

$$
\hat{x}=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}
$$

再进行可学习缩放和平移：

$$
y=\gamma\hat{x}+\beta
$$

它同时维护 running mean 和 running variance，供推理使用。

| 模式 | BatchNorm 使用什么 | Dropout 怎样做 |
|---|---|---|
| `model.train()` | 当前 batch 统计并更新 running stats | 随机丢弃 |
| `model.eval()` | 固定 running stats | 关闭随机丢弃 |

因此忘记 `model.eval()` 会造成验证结果漂移，尤其是单图推理。

小 batch 时统计量噪声大，可以考虑：

- 冻结预训练模型的 BatchNorm；
- 使用 GroupNorm；
- 增大有效 batch；
- 谨慎使用梯度累积——它不会自动把 BN 统计变成大 batch 统计。

---

## 13. 残差连接：ResNet 为什么更容易训练深

普通两层网络试图直接学习目标映射 $H(x)$。残差块改为学习：

$$
F(x)=H(x)-x
$$

最后输出：

$$
y=\operatorname{ReLU}(F(x)+x)
$$

如果某些层暂时没有必要，令 $F(x)\approx0$ 就能近似恒等映射；梯度也有一条更直接的 shortcut 路径。

### 13.1 Shape 相同：直接相加

```text
输入 x                         [B,32,32,32]
主分支 Conv3×3 → BN → ReLU     [B,32,32,32]
       Conv3×3 → BN            [B,32,32,32]
捷径分支 identity(x)            [B,32,32,32]
相加                            [B,32,32,32]
ReLU                            [B,32,32,32]
```

逐元素相加要求两个张量 Shape 完全一致。

### 13.2 通道或空间变化：使用 projection shortcut

例如要把 `[B,32,32,32]` 下采样为 `[B,64,16,16]`：

```text
主分支：3×3 Conv, stride=2, 32→64 → [B,64,16,16]
        3×3 Conv, stride=1, 64→64 → [B,64,16,16]

捷径：  1×1 Conv, stride=2, 32→64 → [B,64,16,16]

相加                                  [B,64,16,16]
```

### 13.3 可运行的 BasicBlock

```python
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        main_output = self.main(x)
        shortcut_output = self.shortcut(x)
        return self.relu(main_output + shortcut_output)
```

---

## 14. 一个小型 ResNet：从 `[B,3,32,32]` 到 `[B,10]`

```python
class SmallResNet(nn.Module):
    def __init__(self, class_count=10):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.stage1 = BasicBlock(32, 32, stride=1)
        self.stage2 = BasicBlock(32, 64, stride=2)
        self.stage3 = BasicBlock(64, 128, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, class_count)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

输入一批 32 张 RGB 32×32 图片：

| 层 | 输入 | 输出 | 说明 |
|---|---|---|---|
| Input | — | `[32,3,32,32]` | NCHW |
| Stem Conv3×3 | `[32,3,32,32]` | `[32,32,32,32]` | 通道 3→32 |
| Stage1 | `[32,32,32,32]` | `[32,32,32,32]` | identity shortcut |
| Stage2 | `[32,32,32,32]` | `[32,64,16,16]` | stride 2 + projection |
| Stage3 | `[32,64,16,16]` | `[32,128,8,8]` | stride 2 + projection |
| GAP | `[32,128,8,8]` | `[32,128,1,1]` | 每通道汇总 |
| Flatten | `[32,128,1,1]` | `[32,128]` | 保留 batch |
| Linear | `[32,128]` | `[32,10]` | 10 类 logits |

验证 Shape 和参数量：

```python
network = SmallResNet(class_count=10)
dummy_images = torch.randn(32, 3, 32, 32)
dummy_logits = network(dummy_images)

print(dummy_logits.shape)  # torch.Size([32, 10])
print(sum(p.numel() for p in network.parameters()))  # 308650
```

这 308,650 是可训练参数数目，BatchNorm 的 running mean/variance 属于 buffer，不计入 `model.parameters()`。

> [!tip] 先用假数据做 Shape 测试
> 在接入真实数据和训练循环前，先用 `torch.randn` 走通 forward。这样模型结构错误与数据读取错误不会混在一起。

---

## 15. 从零训练还是迁移学习

### 15.1 什么时候从零训练

适合从零训练的情况：

- 数据量足够大；
- 图像域与常见自然图片差异很大；
- 需要研究网络结构本身；
- 模型非常小，任务很简单。

### 15.2 什么时候优先迁移学习

中小型真实项目通常先尝试预训练模型。预训练 backbone 已经学到大量边缘、纹理和形状特征，只需把分类头换成自己的类别数。

```python
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

for parameter in model.parameters():
    parameter.requires_grad = False

input_features = model.fc.in_features
model.fc = nn.Linear(input_features, 2)
```

第一阶段只训练新分类头：

```python
optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3)
```

第二阶段可以解冻最后一部分 backbone，用更小学习率微调：

```python
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

optimizer = torch.optim.AdamW([
    {"params": model.layer4.parameters(), "lr": 1e-5},
    {"params": model.fc.parameters(), "lr": 1e-4},
])
```

迁移学习要配套使用预训练权重要求的预处理。不要加载预训练权重后随意换一组 Normalize，却仍期待原有效果。

---

## 16. 一套可靠的训练顺序

不要一开始就上大模型跑几十小时。按下面顺序排查更快。

### 16.1 第 1 关：检查数据

随机展示至少几十张图片，并同时显示标签：

- 图像方向是否正确；
- RGB/BGR 是否混淆；
- 标签索引是否对应类别名；
- 增强后是否仍保持标签；
- 是否存在损坏文件和近重复图片。

### 16.2 第 2 关：Shape 单元测试

```python
model = SmallResNet(class_count=10)
x = torch.randn(4, 3, 32, 32)
y = model(x)
assert y.shape == (4, 10)
assert torch.isfinite(y).all()
```

### 16.3 第 3 关：故意过拟合一个小 batch

固定 8～32 张图片，关闭强增强，反复训练同一批。如果连训练准确率都无法接近 100%，优先怀疑：

- 标签错位；
- Loss 用法错误；
- 参数未交给 optimizer；
- 学习率极端；
- forward 中意外 `detach`；
- 输入标准化严重错误。

这一关通过后，再讨论泛化。

### 16.4 第 4 关：跑一个弱基线

小模型、少量 epoch、简单增强，先确认整个闭环。记录：

- 配置与随机种子；
- train / val Loss；
- train / val accuracy；
- 学习率；
- 每轮耗时；
- 最佳 checkpoint 对应的 epoch。

### 16.5 第 5 关：一次只改一个主要变量

例如依次比较：

1. 无增强 vs 合理增强；
2. 从零训练 vs 预训练；
3. 不同学习率；
4. 不同输入分辨率；
5. 类别加权或重采样。

否则分数变化后无法知道究竟是哪项改动造成的。

---

## 17. 怎样读训练曲线

| 现象 | 常见解释 | 优先行动 |
|---|---|---|
| train、val Loss 都不降 | 没学到 | 查数据、梯度、LR、Loss |
| train 很好，val 很差 | 过拟合或分布差异 | 增强、正则、更多数据、查切分 |
| train、val 都缓慢改善 | 可能正常但学习率偏小 | 看梯度和 LR 调度 |
| Loss 变 NaN | 数值问题 | 降 LR、查输入、梯度裁剪、混合精度 |
| accuracy 高但 macro F1 低 | 类别不平衡 | 看每类指标和混淆矩阵 |
| val 异常高 | 泄漏或重复 | 按实体重切、查重复文件 |
| 线上差、离线好 | 预处理或分布偏移 | 比对完整输入管线 |

训练集准确率与验证集准确率之间的差距叫泛化间隙，但不能只凭一个数字诊断。要结合 Loss、类别分布和错误样本一起看。

---

## 18. 评估不应只有 accuracy

### 18.1 混淆矩阵

二分类混淆矩阵：

| 真实 \ 预测 | 预测横线 | 预测竖线 |
|---|---:|---:|
| 真实横线 | TN 或正确横线 | 横线被判竖线 |
| 真实竖线 | 竖线被判横线 | TP 或正确竖线 |

具体哪个类别称为 positive 需要先定义，不能只套符号。

### 18.2 类别不平衡时

至少同时看：

- 每类 precision；
- 每类 recall；
- macro F1；
- PR-AUC；
- 混淆矩阵；
- 不同阈值下的业务代价。

99% 都是正常样本时，永远预测正常也有 99% accuracy，但异常 recall 是 0。

### 18.3 按业务切片

把错误按来源拆开：

- 分辨率；
- 光照和模糊程度；
- 摄像头或医院；
- 新旧时间段；
- 遮挡程度；
- 人群或产品型号。

总体均值可能掩盖某个关键子群体完全失效。

### 18.4 置信度不是天然可信概率

Softmax 0.99 只说明模型的归一化输出很尖锐，不保证真实正确率就是 99%。高风险场景应检查校准，并在独立验证集上选择阈值。

---

## 19. 分类、检测和分割的共同骨架

三类视觉任务通常都先用 CNN 或视觉 Transformer 提取特征，但输出目标不同。

| 任务 | 输入示例 | 输出示例 | 解决什么问题 |
|---|---|---|---|
| 分类 | `[B,3,224,224]` | `[B,K]` | 整张图是什么 |
| 检测 | `[B,3,640,640]` | 每图若干 box、类别、置信度 | 什么东西在哪里 |
| 语义分割 | `[B,3,H,W]` | `[B,K,H,W]` | 每个像素属于哪类 |

### 19.1 检测中的 Shape 直觉

backbone 可能产生多尺度特征：

```text
P3：[B,256,80,80]   检测较小目标
P4：[B,256,40,40]   检测中等目标
P5：[B,256,20,20]   检测较大目标
```

检测头再为每个位置预测类别与边界框参数。训练时不仅有分类 Loss，还有框回归 Loss 和匹配策略。

### 19.2 分割中的 Shape 直觉

如果有 5 个语义类别，输出 logits 是 `[B,5,H,W]`。对每个像素沿类别维取 argmax：

```python
mask = segmentation_logits.argmax(dim=1)  # [B,H,W]
```

编码器下采样提取语义，解码器上采样恢复空间分辨率。skip connection 常把浅层高分辨率细节传给解码器。

> [!important] 分类经验可以迁移，但不能原样照搬
> 分类只关心整图标签；检测和分割还关心位置。过度池化对分类可能无害，对小目标和细边界却可能致命。

---

## 20. 模型保存、恢复训练与部署推理

### 20.1 只推理时保存什么

至少保存：

```python
torch.save({
    "model_state": model.state_dict(),
    "class_to_idx": train_dataset.class_to_idx,
    "input_size": [224, 224],
    "mean": mean,
    "std": std,
}, "classifier.pt")
```

模型权重离不开配套元数据：类别顺序、输入大小、颜色空间和标准化都属于模型契约。

### 20.2 要继续训练时再多保存什么

```python
torch.save({
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "scheduler_state": scheduler.state_dict(),
    "best_val_loss": best_val_loss,
}, "resume_checkpoint.pt")
```

只加载模型权重可以推理，但无法精确恢复 optimizer 的动量、学习率调度位置等训练状态。

### 20.3 单图推理的可靠顺序

```text
读取图片
→ 强制转 RGB
→ 与验证阶段相同的 Resize / Crop
→ ToTensor / Normalize
→ 增加 batch 维度
→ 移到正确 device
→ model.eval()
→ torch.inference_mode()
→ 得到 logits
→ softmax 或业务阈值
→ 用保存的类别映射解释结果
```

### 20.4 导出前后必须做一致性测试

无论导出到何种运行时，都保留一组固定输入，对比：

- 源 PyTorch logits；
- 导出模型 logits；
- argmax 类别；
- 误差容差；
- 目标硬件延迟、吞吐和峰值内存。

量化可能改变输出，不能只检查“文件成功生成”。量化后要重跑完整验证集和关键业务切片。

---

## 21. 常见故障：按症状定位

| 症状 | 高概率原因 | 立刻检查 |
|---|---|---|
| `expected ... channels` | NCHW/NHWC 或通道数错 | 输入 Shape、RGB/灰度 |
| Flatten 后 Linear 报错 | 手算维度错误 | 在 flatten 前后打印 Shape |
| 参数量突然巨大 | 太早展开大特征图 | 使用 GAP 或继续下采样 |
| 残差相加报错 | 主分支与 shortcut Shape 不同 | 加 1×1 projection |
| Loss 不降 | 标签、LR、梯度或数据错误 | 先过拟合一个 batch |
| 验证结果每次变 | 忘记 `eval()` 或验证含随机增强 | 分离 transform |
| GPU 显存爆 | batch/分辨率/激活过大 | 降 batch、混合精度、梯度检查点 |
| 小 batch 训练不稳 | BN 统计噪声大 | GroupNorm 或冻结 BN |
| 离线高、线上低 | 预处理不一致或分布偏移 | 逐像素比对管线 |
| 某类从不被预测 | 类别不平衡或映射错误 | 混淆矩阵、class_to_idx |
| 分数高得不真实 | 泄漏、近重复、背景捷径 | 按实体切分、查重复 |

### 21.1 两条最值钱的调试断言

```python
assert images.ndim == 4              # [B,C,H,W]
assert labels.ndim == 1              # [B]
assert images.size(0) == labels.size(0)
assert images.dtype == torch.float32
assert labels.dtype == torch.long
assert torch.isfinite(images).all()
```

### 21.2 检查梯度是否存在

```python
loss.backward()

for name, parameter in model.named_parameters():
    if parameter.grad is None:
        print("no gradient:", name)
    elif not torch.isfinite(parameter.grad).all():
        print("bad gradient:", name)
```

不是每个冻结参数都应有梯度，所以先确认 `requires_grad` 是否符合设计。

---

## 22. 从本章可以推出的关键认识

### 22.1 通道数不是图片数量

`[B,64,16,16]` 表示一批图片的 64 种特征，不是 64 张图片。图片数量永远在第 0 维 $B$。

### 22.2 卷积不会自动让空间尺寸减半

空间尺寸由 kernel、stride、padding 和 dilation 共同决定。`Conv2d(..., 3, padding=1, stride=1)` 保持尺寸；`stride=2` 才通常减半。

### 22.3 输出通道数等于卷积核组数

`Conv2d(4,8,3)` 有 8 组卷积核，每组都读取 4 个输入通道，所以输出 8 个通道。

### 22.4 分类器学的是特征组合

最后的 Linear 并不直接看原始像素。它看 GAP 后的 8 维或 128 维特征，并学习哪些特征组合支持哪个类别。

### 22.5 好结果来自完整系统

网络结构只是其中一部分。数据切分、增强、Loss、优化、验证、类别映射、预处理一致性和错误分析共同决定模型能否使用。

---

## 23. 动手练习：不要只读

### 练习 1：改变噪声

把 `noise_std` 从 0.15 依次改为 0.3、0.5、0.8，记录：

- 训练准确率；
- 验证准确率；
- 错误样本长什么样；
- 模型容量是否还是瓶颈。

### 练习 2：去掉 Conv2

把模型改成：

```text
Conv1 → ReLU → GAP → Linear
```

重新计算参数量并训练。思考：这个简单任务是否真的需要两层卷积？

### 练习 3：用 MLP 做对照

```python
mlp = nn.Sequential(
    nn.Flatten(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
)
```

比较两者：

- 参数量；
- 准确率；
- 当线出现在训练未覆盖的位置时的表现；
- 对噪声的鲁棒性。

### 练习 4：做一个会改变标签的增强

把图片旋转 90°，同时把标签 `0 ↔ 1`。如果旋转图片但不改标签，观察训练会发生什么。

### 练习 5：扩展到四分类

增加：

- 横线；
- 竖线；
- 主对角线；
- 副对角线。

需要同时修改：数据生成逻辑、分类头输出数、类别名和评估混淆矩阵。

---

## 24. 学完验收清单

- [ ] 能解释 `[B,C,H,W]` 的每一维
- [ ] 能手算一个 3×3 卷积窗口
- [ ] 能手算完整 5×5 输入得到的 3×3 输出
- [ ] 能用公式计算 Conv 输出空间尺寸
- [ ] 能解释输入通道、输出通道和卷积核 Shape 的关系
- [ ] 能计算 Conv 与 Linear 参数量
- [ ] 能逐层写出 TinyLineCNN 的 Shape
- [ ] 能解释为什么训练时返回 logits 而不是 Softmax
- [ ] 能从 $p-y$ 解释交叉熵的梯度方向
- [ ] 能独立写出 train / eval 两套循环
- [ ] 能保存并用全新模型对象重新加载权重
- [ ] 能解释 Pooling、GAP 和感受野
- [ ] 能解释 ResNet 的 identity 与 projection shortcut
- [ ] 能区分训练增强和验证预处理
- [ ] 能先过拟合一个 batch 再排查泛化
- [ ] 能检查混淆矩阵和错误样本，而非只看 accuracy
- [ ] 能保证线上预处理与验证阶段一致

> [!success] 真正掌握 CNN 的标准
> 不是背出“卷积、池化、全连接”，而是拿到任意网络后，能沿着数据流说清每层输入输出、参数怎样学习、Loss 怎样反传、训练结果怎样验证，以及保存后的模型怎样可靠地处理一张新图片。

下一章：[[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。
