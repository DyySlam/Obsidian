---
tags:
  - 深度学习
  - ViT
  - Transformer
  - 计算机视觉
  - 基础
  - PyTorch
created: 2026-07-22
aliases:
  - Vision Transformer
  - 视觉Transformer
  - 图像Transformer
---

# ViT 完整流程详解

> [!abstract] 概述
> 本文详细拆解 **Vision Transformer（ViT）** 从图片到分类输出的完整流程。以 ImageNet 分类为例，配合 PyTorch 代码和维度变化，逐步讲清 Patch Embedding、Class Token、Positional Embedding 等核心概念。
>
> ViT 的核心思想：**把图片切成小方块（Patch），当作"词"喂给 Transformer**，用 [[Transformer完整流程详解]] 的 Self-Attention 来理解图像。

## 流程总览

```mermaid
flowchart TD
    S0["第0步: 数据预处理<br/>RGB [3, 224, 224]"] --> S1

    subgraph S1["阶段一: 图像转序列"]
        P1["切 Patch<br/>16x16 小块"] --> P2["线性投影<br/>每个 Patch → 768 维向量"]
        P2 --> P3["加 Class Token<br/>前面拼一个可学习向量"]
        P3 --> P4["加位置编码<br/>告诉模型每个 Patch 的位置"]
    end

    S1 --> S2

    subgraph S2["阶段二: Transformer Encoder（重复 N 次）"]
        E1["Multi-Head Self-Attention<br/>每个 Patch 看向所有 Patch"] --> E2["Add & Norm"]
        E2 --> E3["Feed-Forward Network<br/>768→3072→768"]
        E3 --> E4["Add & Norm"]
        E4 -->|重复 12/24 层| E1
    end

    S2 --> S3

    subgraph S3["阶段三: 分类输出"]
        C1["取 Class Token<br/>[197, 768] → [768]"] --> C2["LayerNorm"]
        C2 --> C3["MLP Head<br/>768 → 1000"]
        C3 --> C4["CrossEntropyLoss<br/>内部 Softmax"]
    end

    S3 --> DONE["Loss 标量<br/>用于反向传播"]

    style S0 fill:#e1f5fe
    style P1 fill:#f3e5f5
    style P2 fill:#f3e5f5
    style P3 fill:#f3e5f5
    style P4 fill:#f3e5f5
    style E1 fill:#e8f5e9
    style E2 fill:#e8f5e9
    style E3 fill:#e8f5e9
    style E4 fill:#e8f5e9
    style C1 fill:#fff3e0
    style C2 fill:#fff3e0
    style C3 fill:#fff3e0
    style C4 fill:#fce4ec
    style DONE fill:#c8e6c9
```

> [!tip] ViT 的核心思想
> **CNN 靠卷积核"滑动扫描"提取局部特征；ViT 靠 Self-Attention 让每个图像块同时看到所有其他块，直接建模全局关系。**
>
> 类比：CNN 像摄影师拿放大镜逐块检查画面；ViT 像摄影师把照片切成网格，一次性铺在桌上，同时看所有小块之间的关系。

---

## 前置知识：为什么要用 Transformer 处理图像？

### CNN 的局限性

> [!warning] CNN 的三大局限
> 1. **局部感受野**：卷积核只看局部，要堆很多层才能看到全图
> 2. **归纳偏置过强**：平移不变性 + 局部性假设，对某些任务反而是限制
> 3. **长距离建模弱**：左上角和右下角的像素要经过很多层才能"交流"

### ViT 的解法

| CNN 痛点 | ViT 解法 |
|----------|----------|
| 局部感受野 | Self-Attention 第一层就能看到全图 |
| 归纳偏置强 | 几乎无归纳偏置，靠数据自己学 |
| 长距离建模弱 | 任意两个 Patch 距离恒为 1 |

> [!important] 代价是什么？
> ViT 几乎没有归纳偏置（不假设平移不变性、不假设局部性），所以**需要大量数据**才能学好。小数据集上不如 CNN，大数据集上碾压 CNN。

---

## 第 0 步：数据预处理

与 [[CNN完整流程详解]] 完全一样：

```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),                              # [3, 224, 224], 值域 [0, 1]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

**输出：`[3, 224, 224]`**

> [!note] 和 CNN 一样，不展平！
> ViT 也不展平输入图片。但它的处理方式跟 CNN 不同：CNN 用卷积核扫描，ViT 用切 Patch 的方式把图片变成"词序列"。

---

## 第 1 步：切 Patch（图像 → 序列）

### 1.1 切分操作

把 224x224 的图片切成 16x16 的小块：

$$
\text{Patches}: \quad \mathbb{R}^{3 \times 224 \times 224} \longrightarrow \mathbb{R}^{N \times (3 \times 16 \times 16)}
$$

| 参数 | 值 | 说明 |
|------|-----|------|
| 图片尺寸 | 224 x 224 | - |
| Patch 大小 | 16 x 16 | 每个小块 |
| Patch 数量 | $N = (224/16)^2 = 196$ | 共 196 个小块 |
| 每个 Patch 向量 | $3 \times 16 \times 16 = 768$ | RGB 三通道展平 |

```mermaid
graph TD
    subgraph 输入图片["输入 [3, 224, 224]"]
        P1["Patch 1<br/>3x16x16"]
        P2["Patch 2<br/>3x16x16"]
        P3["..."]
        P196["Patch 196<br/>3x16x16"]
    end

    subgraph 展平["每个 Patch 展平"]
        F1["768 维向量"]
        F2["768 维向量"]
        F3["..."]
        F196["768 维向量"]
    end

    输入图片 -->|切 16x16 小块| 展平

    style 输入图片 fill:#e1f5fe
    style 展平 fill:#f3e5f5
```

> [!example] 类比
> 运镜小车把一整段连续视频按每秒 1 帧切成一张张图片。ViT 把一张大图按 16x16 像素切成一个个小方块。每个小方块就是 Transformer 要处理的一个"词"。

### 1.2 代码实现

```python
# 方法 1: 手动切分
def patchify(images, patch_size=16):
    # images: [batch, 3, 224, 224]
    B, C, H, W = images.shape
    num_patches = (H // patch_size) * (W // patch_size)  # 196

    # 重排维度: [B, C, H, W] → [B, num_patches, C * P * P]
    patches = images.view(B, C, H // patch_size, patch_size,
                          W // patch_size, patch_size)
    patches = patches.permute(0, 2, 4, 1, 3, 5)         # [B, 14, 14, 3, 16, 16]
    patches = patches.reshape(B, num_patches, -1)          # [B, 196, 768]
    return patches

# 方法 2: 用卷积等效实现（更优雅，实际代码常用）
patch_embed = nn.Conv2d(3, 768, kernel_size=16, stride=16)
# 输入 [B, 3, 224, 224] → 输出 [B, 768, 14, 14] → 展平 → [B, 196, 768]
```

> [!note] 为什么用 Conv2d 等效切 Patch？
> `Conv2d(kernel=16, stride=16)` 的卷积核大小等于步长，没有重叠，等价于把图片切成 16x16 小块并对每块做线性投影。比手动切更高效。

---

## 第 2 步：线性投影（Patch Embedding）

### 2.1 投影操作

每个 Patch 是 768 维向量，但这是原始像素的展平，没有语义。用线性层把它投影成模型维度：

$$
E = \text{Linear}(\text{Patches}) \in \mathbb{R}^{N \times D}
$$

| 参数 | 值 | 说明 |
|------|-----|------|
| 输入维度 | 768 ($= 3 \times 16 \times 16$) | 每个 Patch 的原始像素数 |
| 输出维度 | $D = 768$ | 模型维度（ViT-Base 配置） |

> [!note] 巧合还是设计？
> ViT-Base 中 $D=768$，恰好等于 $3 \times 16 \times 16 = 768$。这不是巧合，是为了简化设计。更大的 ViT-Large（$D=1024$）和 ViT-Huge（$D=1280$）则不同。

```python
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2      # 196
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [batch, 3, 224, 224]
        x = self.proj(x)                   # [batch, 768, 14, 14]
        x = x.flatten(2).transpose(1, 2)   # [batch, 196, 768]
        return x
```

**输出形状：`[batch, 196, 768]`**

> [!important] 理解 Patch Embedding
> 现在图片变成了一个"句子"：196 个"词"，每个"词"是 768 维向量。这跟 NLP 中 Transformer 的输入完全一致！
>
> | NLP | ViT |
> |-----|-----|
> | 词（Word） | 图像块（Patch） |
> | 词嵌入（Word Embedding） | Patch Embedding |
> | 句子长度 $L$ | Patch 数量 $N=196$ |
> | 模型维度 $d$ | 模型维度 $D=768$ |

---

## 第 3 步：加 Class Token（分类 token）

### 3.1 为什么要 Class Token？

ViT 借鉴了 BERT 的 `[CLS]` token 做法：在序列最前面拼一个**可学习的特殊向量**，让它通过 Self-Attention 跟所有 Patch 交互，最终用这个 token 的输出做分类。

$$
E' = [\text{CLS\_token}; E_1; E_2; \cdots; E_N]
$$

```mermaid
graph LR
    CLS["Class Token<br/>[1, 768]<br/>可学习"] --> CAT
    P1["Patch 1<br/>[1, 768]"] --> CAT
    P2["Patch 2<br/>[1, 768]"] --> CAT
    P3["..."] --> CAT
    PN["Patch 196<br/>[1, 768]"] --> CAT
    CAT["拼接后<br/>[197, 768]"]

    style CLS fill:#fff3e0
    style P1 fill:#e1f5fe
    style P2 fill:#e1f5fe
    style PN fill:#e1f5fe
    style CAT fill:#c8e6c9
```

**序列长度从 196 变成 197。**

> [!example] 类比
> 运镜小车有 196 个传感器（Patch），每个传感器记录一块区域的数据。Class Token 就像车上的"总指挥"——它本身不直接观测画面，但通过 Self-Attention 听取所有传感器的汇报后，做最终决策。
>
> 为什么不直接对 196 个 Patch 做平均（像 CNN 的 GAP）？因为 Class Token 是**可学习的**，能学会"该关注哪些 Patch 的信息"。

### 3.2 代码实现

```python
class Tokenizer(nn.Module):
    def __init__(self, embed_dim=768, num_patches=196):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))   # [1, 1, 768]

    def forward(self, x):
        # x: [batch, 196, 768]
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)       # [batch, 1, 768]
        x = torch.cat([cls_tokens, x], dim=1)                         # [batch, 197, 768]
        return x
```

---

## 第 4 步：加位置编码（Positional Embedding）

### 4.1 为什么还需要位置编码？

与 [[Transformer完整流程详解]] 中的原因一样：Self-Attention 本身没有顺序概念。196 个 Patch 打乱顺序后，Attention 的结果不变。必须告诉模型"这个 Patch 来自图片的哪个位置"。

### 4.2 ViT 的做法

ViT 用**可学习的位置编码**（而非正弦/余弦）：

$$
E'' = E' + \text{PosEmbed}
$$

$$
\text{PosEmbed} \in \mathbb{R}^{(N+1) \times D}
$$

| 位置编码方式 | 来源 | 使用场景 |
|-------------|------|----------|
| 正弦/余弦 | 固定公式 | 原始 Transformer |
| 可学习 | 训练优化 | ViT（更灵活） |

```python
class PositionalEmbedding(nn.Module):
    def __init__(self, num_patches=196, embed_dim=768):
        super().__init__()
        # 197 = 196 patches + 1 class token
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

    def forward(self, x):
        # x: [batch, 197, 768]
        return x + self.pos_embed
```

> [!tip] 位置编码的可视化
> 训练好的 ViT 位置编码呈现出明显的 2D 网格结构——相邻位置的位置编码向量也相似。说明模型确实学到了空间位置关系。

---

## 第 5 步：Transformer Encoder

### 5.1 结构

ViT 的 Encoder Block 与 [[Transformer完整流程详解]] 几乎一样，区别是 ViT **只有 Encoder，没有 Decoder**：

```mermaid
graph TD
    X["输入<br/>[batch, 197, 768]"] --> ATTN["Multi-Head Self-Attention<br/>8 heads, d=96"]
    X --> ADD1["Add"]
    ATTN --> ADD1
    ADD1 --> NORM1["LayerNorm"]
    NORM1 --> FFN["Feed-Forward<br/>768→3072→768"]
    NORM1 --> ADD2["Add"]
    FFN --> ADD2
    ADD2 --> NORM2["LayerNorm"]
    NORM2 --> OUT["输出<br/>[batch, 197, 768]"]

    style X fill:#e1f5fe
    style ATTN fill:#f3e5f5
    style ADD1 fill:#fff3e0
    style NORM1 fill:#fff3e0
    style FFN fill:#e8f5e9
    style ADD2 fill:#fff3e0
    style NORM2 fill:#fff3e0
    style OUT fill:#c8e6c9
```

> [!note] ViT 的 Pre-Norm vs Post-Norm
> 原始 Transformer 用 Post-Norm（先子层后 Add&Norm），ViT 用 **Pre-Norm**（先 Norm 后子层）：
>
> - Post-Norm: $x' = \text{Norm}(x + \text{SubLayer}(x))$
> - Pre-Norm: $x' = x + \text{SubLayer}(\text{Norm}(x))$
>
> Pre-Norm 训练更稳定，深层网络收敛更好。

### 5.2 ViT 的 Self-Attention 在做什么？

每个 Patch（包括 Class Token）同时看向所有 197 个位置（自己 + 196 个其他 Patch）：

$$
\text{Attn}_{i,j} = \text{softmax}\left(\frac{Q_i K_j^T}{\sqrt{d_k}}\right)
$$

> [!important] Attention 的物理意义
> - 左上角的 Patch 可能强烈关注右下角的 Patch（发现远距离的纹理一致性）
> - Class Token 可能关注所有包含关键物体的 Patch
> - 这就是 ViT 优于 CNN 的地方：**第一层就能建模全局关系**

### 5.3 代码实现

```python
class ViTBlock(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads)  # 复用 Transformer 的
        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = embed_dim * mlp_ratio        # 768 * 4 = 3072
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),     # 768 → 3072
            nn.GELU(),                              # GELU 比 ReLU 更平滑
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),     # 3072 → 768
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-Norm: Norm → SubLayer → Add
        x = x + self.dropout(self.attention(self.norm1(x)))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x
```

> [!note] GELU vs ReLU
> ViT 用 GELU（Gaussian Error Linear Unit）而非 ReLU：
>
> $$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$
>
> GELU 在 0 附近更平滑，梯度更友好。BERT、GPT、ViT 都用 GELU。

### 5.4 堆叠 N 层

ViT 有三个配置：

| 配置 | 层数 | 模型维度 | 头数 | MLP 比率 | 参数量 |
|------|------|----------|------|----------|--------|
| ViT-Base | 12 | 768 | 12 | 4 | 86M |
| ViT-Large | 24 | 1024 | 16 | 4 | 307M |
| ViT-Huge | 32 | 1280 | 16 | 4 | 632M |

```python
class TransformerEncoder(nn.Module):
    def __init__(self, num_layers=12, embed_dim=768, num_heads=12):
        super().__init__()
        self.blocks = nn.ModuleList([
            ViTBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)     # 最终 LayerNorm

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.norm(x)
```

---

## 第 6 步：取 Class Token 做分类

### 6.1 操作

经过 12 层 Transformer Encoder 后，序列仍然是 `[197, 768]`。但我们只取 Class Token（第 0 个位置）的输出：

$$
z_{cls} = \text{Encoder}(E'')_{0} \in \mathbb{R}^{768}
$$

```python
# x: [batch, 197, 768] → 取第 0 个 token
cls_output = x[:, 0, :]    # [batch, 768]
```

> [!important] 为什么取 Class Token 而不是做 GAP？
> | 方式 | 优点 | 缺点 |
> |------|------|------|
> | Class Token | 可学习，能自适应关注重要 Patch | 增加一个参数 |
> | GAP（像 [[CNN完整流程详解]]） | 无额外参数 | 所有 Patch 等权平均，无法区分 |
>
> 研究表明：ViT 最后一层的 Class Token 已经通过 Attention 融合了所有 Patch 的信息，效果优于直接 GAP。

### 6.2 MLP Head

```python
class MLPHead(nn.Module):
    def __init__(self, embed_dim=768, num_classes=1000):
        super().__init__()
        self.mlp = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        return self.mlp(x)    # [batch, 1000]
```

**输出形状：`[batch, 1000]`（Logits）**

---

## 第 7 步：损失函数

与 [[MLP-DNN完整流程详解]]、[[CNN完整流程详解]]、[[Transformer完整流程详解]] 完全一致：

```python
criterion = nn.CrossEntropyLoss()
loss = criterion(logits, target)   # logits: [batch, 1000], target: [batch]
```

> [!note] 四种架构的损失函数完全一样
> 不管是 DNN、CNN、Transformer 还是 ViT，分类任务都用 `CrossEntropyLoss`（内部 Softmax + 交叉熵）。区别只在前面如何提取特征，最后一步都是 Linear → Logits → Loss。

---

## 完整 PyTorch 代码示例

```python
import torch
import torch.nn as nn
import math

# 复用 Transformer 笔记中的 MultiHeadAttention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=768, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, D = x.shape
        Q = self.W_Q(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, V).transpose(1, 2).contiguous()
        return self.W_O(ctx.view(B, L, D))


class ViTBlock(nn.Module):
    def __init__(self, d_model=768, num_heads=12, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3,
                 num_classes=1000, d_model=768, num_heads=12,
                 num_layers=12, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2        # 196

        # 阶段一: Patch Embedding + Class Token + Position
        self.patch_embed = nn.Conv2d(in_channels, d_model,
                                      kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        self.pos_drop = nn.Dropout(dropout)

        # 阶段二: Transformer Encoder
        self.blocks = nn.ModuleList([
            ViTBlock(d_model, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        # 阶段三: 分类头
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B = x.shape[0]

        # === 阶段一: 图像 → 序列 ===
        # Patch Embedding
        x = self.patch_embed(x)                     # [B, 768, 14, 14]
        x = x.flatten(2).transpose(1, 2)             # [B, 196, 768]

        # 加 Class Token
        cls = self.cls_token.expand(B, -1, -1)      # [B, 1, 768]
        x = torch.cat([cls, x], dim=1)               # [B, 197, 768]

        # 加位置编码
        x = x + self.pos_embed                        # [B, 197, 768]
        x = self.pos_drop(x)

        # === 阶段二: Transformer Encoder ===
        for block in self.blocks:
            x = block(x)                              # [B, 197, 768]
        x = self.norm(x)                              # 最终 LayerNorm

        # === 阶段三: 分类 ===
        cls_output = x[:, 0, :]                       # [B, 768] 取 Class Token
        logits = self.head(cls_output)                # [B, 1000]
        return logits


# === 使用示例 ===
model = ViT(
    img_size=224,
    patch_size=16,
    num_classes=10,        # 用 CIFAR-10
    d_model=768,
    num_heads=12,
    num_layers=12
)

x = torch.randn(4, 3, 224, 224)       # [batch=4, 3, 224, 224]
logits = model(x)
print(f"输出: {logits.shape}")          # [4, 10]

# 参数量统计
total = sum(p.numel() for p in model.parameters())
print(f"参数量: {total / 1e6:.1f}M")    # 约 86M（含位置编码）
```

---

## CNN vs ViT 全面对比

| 对比维度 | CNN（[[CNN完整流程详解\|链接]]） | ViT（本文） |
|----------|------|------|
| **输入处理** | 保持 3D 形状，卷积核扫描 | 切 Patch 转序列 |
| **核心操作** | 卷积（Conv2d） | Self-Attention |
| **感受野** | 逐层扩大，深层才看到全图 | 第一层就看全图 |
| **归纳偏置** | 强（平移不变 + 局部性） | 几乎无 |
| **参数量** | 中等 | 较大 |
| **数据需求** | 小数据也能学好 | 需要大数据 |
| **计算复杂度** | $O(k^2 \cdot C_{in} \cdot C_{out} \cdot H \cdot W)$ | $O(N^2 \cdot D)$, $N$ = Patch 数 |
| **位置信息** | 卷积天然有空间结构 | 需要位置编码 |
| **展平时机** | GAP 后展平 | 一开始就展平成 Patch |
| **分类方式** | GAP → FC | Class Token → MLP |
| **适用场景** | 中小数据集、需要归纳偏置 | 大数据集、需要全局建模 |

> [!tip] 一句话总结
> CNN 像"从局部到整体"逐步理解图像；ViT 像"先看全貌再看细节"，一步到位建立全局关系。

---

## 四大架构对比总览

| 架构 | 核心操作 | 展平时机 | 分类方式 | 链接 |
|------|----------|----------|----------|------|
| DNN | Linear（全连接） | 第一步 | FC → Softmax | [[MLP-DNN完整流程详解]] |
| CNN | Conv2d（卷积） | 最后（GAP 后） | GAP → FC → Softmax | [[CNN完整流程详解]] |
| Transformer | Self-Attention | 不展平 | Linear → Softmax | [[Transformer完整流程详解]] |
| ViT | Self-Attention（图像 Patch） | 切 Patch 时 | Class Token → MLP | 本文 |

> [!important] 共同点
> 不管前面多复杂，**最后一步都是 Linear → Logits → CrossEntropyLoss**。这是所有分类任务的统一出口。

---

## 维度变化速查表

| 步骤 | 操作 | 输出形状（去掉 batch） | 序列长度 |
|------|------|------------------------|----------|
| 输入 | 预处理 | $[3, 224, 224]$ | - |
| Patch Embedding | Conv k16 s16 | $[768, 14, 14]$ → 展平 → $[196, 768]$ | 196 |
| + Class Token | prepend | $[197, 768]$ | 197 |
| + Position | add pos_embed | $[197, 768]$ | 197 |
| Encoder × 12 | Self-Attn + FFN | $[197, 768]$ | 197 |
| 取 Class Token | x[:, 0] | $[768]$ | 1 |
| MLP Head | Linear | $[1000]$ | - |

---

## 常见陷阱与解决方案

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| 忘记加 Class Token | 无法分类 | 没有汇总 token | prepend `cls_token` |
| 忘记位置编码 | Patch 顺序混乱 | Attention 无序 | 加 `pos_embed` |
| Patch 大小选错 | 序列太长/太短 | patch_size 不整除 img_size | 确保 $224 \% P = 0$ |
| 小数据直接用 | 欠拟合 | ViT 无归纳偏置 | 先在大数据上预训练，或用 DeiT |
| 用 ReLU 代替 GELU | 性能下降 | 激活函数不匹配 | 用 GELU |
| 用 BatchNorm | 变长序列出错 | 应该用 LayerNorm | 用 LayerNorm |
| Pre-Norm 和 Post-Norm 混用 | 训练不稳定 | 架构不一致 | ViT 统一用 Pre-Norm |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| Patch | 把图片切成 16x16 的小方块，当作"词" |
| Patch Embedding | 线性投影，把每个 Patch 变成 768 维向量 |
| Class Token | 可学习的特殊向量，汇总所有 Patch 信息用于分类 |
| 位置编码 | 告诉 Self-Attention 每个 Patch 的空间位置 |
| Pre-Norm | 先 LayerNorm 再做子层，训练更稳定 |
| GELU | 比 ReLU 更平滑的激活函数 |
| Self-Attention | 每个 Patch 同时看所有 Patch，建模全局关系 |
| MLP Head | Class Token → Linear → 分类输出 |
| 归纳偏置 | 模型对数据的先验假设，ViT 几乎没有 |
| 感受野 | ViT 第一层就覆盖全图 |

---

## 下一步学习

- [[MLP-DNN完整流程详解]] — DNN 基础：线性层、激活函数、反向传播
- [[CNN完整流程详解]] — CNN：卷积、池化、空间特征提取
- [[Transformer完整流程详解]] — Transformer 原理：Self-Attention、Encoder-Decoder
- [[Attention 可视化]] — 可视化 ViT 的 Attention 在关注什么
- [[DeiT 详解]] — 数据高效的 ViT，小数据集也能用
- [[Swin Transformer]] — 分层 ViT，解决 $O(N^2)$ 复杂度问题
- [[CLS Token vs GAP]] — 分类方式的对比研究
- [[归纳偏置]] — CNN 的归纳偏置 vs ViT 的无偏置
