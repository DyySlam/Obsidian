---
tags:
  - 深度学习
  - Transformer
  - 注意力机制
  - NLP
  - 基础
  - PyTorch
created: 2026-07-22
aliases:
  - 注意力机制
  - 自注意力
  - Self-Attention
  - 编码器-解码器
---

# Transformer 完整流程详解

> [!abstract] 概述
> 本文详细拆解 **Transformer** 从输入到输出的完整流程。以文本翻译（中译英）为例，配合 PyTorch 代码和维度变化，逐步讲清 Self-Attention、Multi-Head Attention、Positional Encoding 等核心概念。
>
> 先从 RNN 的痛点讲起，理解 Transformer 为什么能取代 RNN 成为 NLP 的霸主。

## 流程总览

```mermaid
flowchart TD
    S0["第0步: 数据预处理<br/>分词 + Embedding + 位置编码"] --> S1

    subgraph S1["阶段一: Encoder（编码）"]
        E1["Multi-Head Self-Attention<br/>每个词看向所有词"] --> E2["Add & Norm<br/>残差 + 层归一化"]
        E2 --> E3["Feed-Forward Network<br/>两层全连接 + ReLU"]
        E3 --> E4["Add & Norm<br/>残差 + 层归一化"]
        E4 -->|重复 N 次| E1
    end

    S1 --> S2

    subgraph S2["阶段二: Decoder（解码）"]
        D1["Masked Self-Attention<br/>只看已生成的词"] --> D2["Add & Norm"]
        D2 --> D3["Cross-Attention<br/>看向 Encoder 输出"]
        D3 --> D4["Add & Norm"]
        D4 --> D5["Feed-Forward Network"]
        D5 --> D6["Add & Norm"]
        D6 -->|重复 N 次| D1
    end

    S2 --> S3["阶段三: 输出<br/>Linear + Softmax → 概率"]

    style S0 fill:#e1f5fe
    style E1 fill:#f3e5f5
    style E2 fill:#f3e5f5
    style E3 fill:#f3e5f5
    style E4 fill:#f3e5f5
    style D1 fill:#e8f5e9
    style D2 fill:#e8f5e9
    style D3 fill:#e8f5e9
    style D4 fill:#e8f5e9
    style D5 fill:#e8f5e9
    style D6 fill:#e8f5e9
    style S3 fill:#fff3e0
```

> [!tip] Transformer 的核心思想
> **抛弃 RNN 的顺序处理，用 Self-Attention 让每个词同时看到所有其他词。** 训练时可完全并行，长距离依赖也能一步直达。

---

## 前置知识：RNN 的痛点

### RNN 是怎么工作的？

RNN（循环神经网络）按**时间步**逐个处理词：

$$
h_t = f(W_h \cdot h_{t-1} + W_x \cdot x_t + b)
$$

| 符号 | 含义 |
|------|------|
| $x_t$ | 第 $t$ 个词的输入 |
| $h_{t-1}$ | 上一步的隐藏状态（"记忆"） |
| $h_t$ | 当前步的隐藏状态 |
| $W_h, W_x$ | 可学习权重 |

```mermaid
graph LR
    X1["词1<br/>'我'"] --> R1["RNN<br/>h1"]
    X2["词2<br/>'爱'"] --> R2["RNN<br/>h2"]
    X3["词3<br/>'猫'"] --> R3["RNN<br/>h3"]

    R1 -->|h1| R2
    R2 -->|h2| R3

    style X1 fill:#e1f5fe
    style X2 fill:#e1f5fe
    style X3 fill:#e1f5fe
    style R1 fill:#f3e5f5
    style R2 fill:#f3e5f5
    style R3 fill:#f3e5f5
```

> [!example] 生活类比
> RNN 就像一个人逐字逐句读一本书：读到第 3 个字时，只能记得前面 2 个字的信息。读到最后一个字时，开头的字早就"模糊"了。

### RNN 的三大痛点

| 痛点 | 说明 | 后果 |
|------|------|------|
| **无法并行** | 必须等前一步算完才能算下一步 | 训练极慢，GPU 利用率低 |
| **长距离遗忘** | 信息要经过很多步传递才能到达远处 | 开头的信息到结尾就忘了 |
| **梯度消失/爆炸** | 梯度沿时间步连乘 | 深层 RNN 几乎无法训练 |

> [!warning] 梯度消失的本质
> 反向传播时，梯度要沿时间步连乘：
>
> $$\frac{\partial L}{\partial h_1} = \frac{\partial L}{\partial h_T} \cdot \prod_{t=2}^{T} \frac{\partial h_t}{\partial h_{t-1}}$$
>
> 如果每个 $\frac{\partial h_t}{\partial h_{t-1}} < 1$，连乘 $T$ 次后趋近 0（梯度消失）。
> 如果 $> 1$，连乘后爆炸（梯度爆炸）。
>
> 类比：运镜小车传话游戏——第一个人传给第二个，第二个传给第三个……传到第 100 个人时，原始信息早已面目全非。

### Transformer 如何解决？

| RNN 痛点 | Transformer 解法 |
|----------|------------------|
| 无法并行 | Self-Attention 一步计算所有词的关系，完全并行 |
| 长距离遗忘 | 任意两个词之间距离恒为 1，不存在"远" |
| 梯度消失 | 残差连接 + 层归一化，梯度直接流通 |

---

## 第 0 步：数据预处理（分词 + Embedding + 位置编码）

### 0.1 分词（Tokenization）

把句子切成一个个 Token（词/子词）：

```
"我爱猫" → ["我", "爱", "猫"] → [12, 87, 203]  # 词表索引
```

### 0.2 词嵌入（Embedding）

把词表索引转成稠密向量：

$$
X = \text{Embedding}(\text{token\_ids}) \in \mathbb{R}^{L \times d}
$$

| 符号 | 含义 | 典型值 |
|------|------|--------|
| $L$ | 句子长度（序列长度） | 512 |
| $d$ | 嵌入维度（模型维度） | 512 |

> [!note] Embedding 是什么？
> 把每个词映射成一个 512 维向量。语义相近的词在向量空间中距离也近。这是可学习的，训练过程中不断调整。

### 0.3 位置编码（Positional Encoding）

> [!important] 为什么需要位置编码？
> Self-Attention 本身**没有顺序概念**——"我爱猫"和"猫爱我"对 Attention 来说完全一样！必须手动把位置信息注入进去。

Transformer 使用正弦/余弦位置编码：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

| 符号 | 含义 |
|------|------|
| $pos$ | 词在句子中的位置（0, 1, 2, ...） |
| $i$ | 维度索引 |
| $d$ | 模型维度 |

```mermaid
graph LR
    subgraph 位置编码示意
        P0["pos=0: [sin(0), cos(0), sin(0), cos(0), ...]"]
        P1["pos=1: [sin(1), cos(1), sin(1/100), cos(1/100), ...]"]
        P2["pos=2: [sin(2), cos(2), sin(2/100), cos(2/100), ...]"]
    end

    style P0 fill:#e1f5fe
    style P1 fill:#f3e5f5
    style P2 fill:#e8f5e9
```

最终输入 = 词嵌入 + 位置编码：

$$
X = \text{Embedding}(\text{tokens}) + PE
$$

> [!example] 类比
> 运镜小车拍摄时，每帧画面有内容（词嵌入），还需要知道这是第几帧（位置编码）。位置编码就像时间戳，让模型知道"这个词出现在句子的哪个位置"。

### 0.4 代码实现

```python
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                    # [max_len, d]
        position = torch.arange(0, max_len).unsqueeze(1)      # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)          # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(position * div_term)          # 奇数维度用 cos
        pe = pe.unsqueeze(0)                                    # [1, max_len, d]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]

# 使用
embedding = nn.Embedding(vocab_size, d_model=512)
pos_enc = PositionalEncoding(d_model=512)

token_ids = torch.tensor([[12, 87, 203]])         # [batch, seq_len]
x = embedding(token_ids)                           # [batch, seq_len, d_model]
x = pos_enc(x)                                     # 加入位置信息
```

---

## 第 1 步：Self-Attention（自注意力）

### 1.1 核心思想

> [!important] Self-Attention 在做什么？
> 对于句子中的**每一个词**，计算它与**所有词**（包括自己）的关联程度，然后根据关联程度加权求和。
>
> 类比：运镜小车的多传感器融合——每个传感器不只看自己的数据，还要参考其他所有传感器的读数，根据相关性决定"谁的数据更可信"。

### 1.2 Q、K、V 机制

每个词被投影成三个角色：

$$
Q = X W_Q, \quad K = X W_K, \quad V = X W_V
$$

| 角色 | 含义 | 类比 |
|------|------|------|
| Q（Query） | "我想找什么信息？" | 小车主动发出的查询信号 |
| K（Key） | "我能提供什么信息？" | 其他传感器广播的标签 |
| V（Value） | "我的实际内容是什么？" | 传感器实际读到的数据 |

### 1.3 注意力计算

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
$$

分步拆解：

```mermaid
flowchart LR
    Q["Q<br/>查询矩阵"] --> MM1["QK^T<br/>打分"]
    K["K<br/>键矩阵"] --> MM1
    MM1 -->|÷ √d_k| SCALE["缩放<br/>防止分数过大"]
    SCALE --> SOFT["Softmax<br/>变成概率"]
    SOFT --> MM2["加权求和"]
    V["V<br/>值矩阵"] --> MM2
    MM2 --> OUT["输出<br/>融合了所有词的信息"]

    style Q fill:#e1f5fe
    style K fill:#f3e5f5
    style V fill:#e8f5e9
    style MM1 fill:#fff3e0
    style SCALE fill:#fff3e0
    style SOFT fill:#fce4ec
    style MM2 fill:#fce4ec
    style OUT fill:#c8e6c9
```

| 步骤 | 公式 | 维度 | 作用 |
|------|------|------|------|
| 1. 打分 | $S = Q K^T$ | $[L, L]$ | 每个词对其他所有词的"匹配分" |
| 2. 缩放 | $S = S / \sqrt{d_k}$ | $[L, L]$ | 防止分数过大导致 Softmax 饱和 |
| 3. 归一化 | $A = \text{softmax}(S)$ | $[L, L]$ | 分数变概率（每行和为 1） |
| 4. 加权求和 | $O = A V$ | $[L, d_v]$ | 按权重融合所有词的 Value |

> [!important] 为什么除以 $\sqrt{d_k}$？
> 当 $d_k$ 很大时，$QK^T$ 的值会很大，导致 Softmax 进入梯度饱和区（梯度趋近 0），训练停滞。除以 $\sqrt{d_k}$ 把分数拉回合理范围。

### 1.4 维度变化

以序列长度 $L=10$、模型维度 $d=512$ 为例：

| 变量 | 形状 | 说明 |
|------|------|------|
| 输入 $X$ | $[10, 512]$ | 10 个词，每个 512 维 |
| $W_Q, W_K, W_V$ | $[512, 512]$ | 投影矩阵 |
| $Q, K, V$ | $[10, 512]$ | 投影后的查询/键/值 |
| $QK^T$ | $[10, 10]$ | 10x10 注意力分数矩阵 |
| $\text{softmax}(QK^T/\sqrt{d})$ | $[10, 10]$ | 10x10 注意力权重 |
| 输出 | $[10, 512]$ | 10 个词的融合表示 |

> [!tip] 注意力矩阵的物理意义
> $10 \times 10$ 的注意力矩阵中，第 $i$ 行第 $j$ 列的值表示"第 $i$ 个词对第 $j$ 个词的关注程度"。例如在"我爱猫"中，"爱"对"我"和"猫"的注意力可能都很高。

### 1.5 代码实现

```python
class SelfAttention(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.d_k = d_model

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        Q = self.W_Q(x)                               # [batch, L, d]
        K = self.W_K(x)                               # [batch, L, d]
        V = self.W_V(x)                               # [batch, L, d]

        scores = torch.matmul(Q, K.transpose(-2, -1))  # [batch, L, L]
        scores = scores / math.sqrt(self.d_k)           # 缩放
        attn_weights = torch.softmax(scores, dim=-1)    # [batch, L, L]
        output = torch.matmul(attn_weights, V)           # [batch, L, d]
        return output
```

---

## 第 2 步：Multi-Head Attention（多头注意力）

### 2.1 为什么要多头？

单个 Attention 只能学一种关系。用多个"头"并行关注不同方面的关系：

| 头 | 可能关注的关系 |
|----|---------------|
| 头 1 | 主谓关系（谁做了什么） |
| 头 2 | 修饰关系（形容词修饰名词） |
| 头 3 | 指代关系（"他"指代谁） |
| 头 4 | 语法结构 |
| ... | ... |

### 2.2 计算过程

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O
$$

$$
\text{head}_i = \text{Attention}(Q W_Q^i, K W_K^i, V W_V^i)
$$

```mermaid
graph TD
    X["输入 X<br/>[batch, L, 512]"] --> H1["头1: Attention<br/>d=64"]
    X --> H2["头2: Attention<br/>d=64"]
    X --> H3["头3: Attention<br/>d=64"]
    X --> HN["...头8<br/>d=64"]
    H1 --> CAT["Concat<br/>[batch, L, 512]"]
    H2 --> CAT
    H3 --> CAT
    HN --> CAT
    CAT --> WO["线性投影 W_O<br/>[batch, L, 512]"]

    style X fill:#e1f5fe
    style H1 fill:#f3e5f5
    style H2 fill:#f3e5f5
    style H3 fill:#f3e5f5
    style HN fill:#f3e5f5
    style CAT fill:#fff3e0
    style WO fill:#e8f5e9
```

> [!note] 维度分配
> 如果 `d_model=512`，`num_heads=8`，则每个头的维度 $d_k = 512/8 = 64$。8 个头各算各的，最后拼接回 512。

### 2.3 代码实现

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads                # 每个头的维度

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # 投影并拆分成多头: [batch, L, d] → [batch, L, heads, d_k] → [batch, heads, L, d_k]
        Q = self.W_Q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)          # [batch, heads, L, d_k]

        # 拼接所有头: [batch, heads, L, d_k] → [batch, L, d_model]
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, seq_len, d_model)
        return self.W_O(context)
```

---

## 第 3 步：Add & Norm（残差连接 + 层归一化）

### 3.1 残差连接（Add）

$$
x' = x + \text{SubLayer}(x)
$$

> [!important] 为什么需要残差？
> 深层网络中梯度容易消失。残差连接让梯度可以"跳过"子层直接传播，类似 [[CNN完整流程详解]] 中的 ResNet 思想。
>
> 类比：运镜小车传输视频信号时，如果只依赖中继站逐级转发（子层），信号会衰减。加一条直通线（残差），原始信号直接到达终点，不衰减。

### 3.2 层归一化（Norm）

$$
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sigma} + \beta
$$

| 归一化方式 | 计算维度 | 适用场景 |
|------------|----------|----------|
| **BatchNorm** | 跨样本，同通道 | CNN（[[CNN完整流程详解]]） |
| **LayerNorm** | 跨特征维度，同一样本 | Transformer/RNN |

> [!tip] BatchNorm vs LayerNorm
> - BatchNorm：一个 batch 内所有样本在同一通道上求均值 → 需要 batch 足够大
> - LayerNorm：同一个样本的所有特征上求均值 → 不依赖 batch 大小
>
> Transformer 用 LayerNorm 是因为序列长度可变，且 batch 可能很小。

### 3.3 组合

```python
# 标准 Transformer 块中的 Add & Norm
x = LayerNorm(x + MultiHeadAttention(x))
```

---

## 第 4 步：Feed-Forward Network（前馈网络）

### 4.1 结构

两层全连接，中间加 ReLU：

$$
\text{FFN}(x) = \max(0, x W_1 + b_1) W_2 + b_2
$$

| 参数 | 形状 | 说明 |
|------|------|------|
| $W_1$ | $[d, d_{ff}]$ | 升维，通常 $d_{ff} = 4d = 2048$ |
| $W_2$ | $[d_{ff}, d]$ | 降回原始维度 |

```python
class FeedForward(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)    # 512 → 2048
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(d_ff, d_model)    # 2048 → 512

    def forward(self, x):
        return self.linear2(self.relu(self.linear1(x)))
```

> [!note] FFN 的作用
> Self-Attention 负责词与词之间的信息融合，FFN 负责对**每个词独立地**做非线性变换。先升维（512→2048）增加表达能力，再降回来。

---

## 第 5 步：Encoder Block（编码器块）

### 5.1 完整结构

一个 Encoder Block = Self-Attention + Add&Norm + FFN + Add&Norm

```mermaid
graph TD
    X["输入 X"] --> ATTN["Multi-Head Self-Attention"]
    X --> ADD1["Add"]
    ATTN --> ADD1
    ADD1 --> NORM1["LayerNorm"]
    NORM1 --> FFN["Feed-Forward Network<br/>512→2048→512"]
    NORM1 --> ADD2["Add"]
    FFN --> ADD2
    ADD2 --> NORM2["LayerNorm"]
    NORM2 --> OUT["输出<br/>（送入下一个 Block 或 Decoder）"]

    style X fill:#e1f5fe
    style ATTN fill:#f3e5f5
    style ADD1 fill:#fff3e0
    style NORM1 fill:#fff3e0
    style FFN fill:#e8f5e9
    style ADD2 fill:#fff3e0
    style NORM2 fill:#fff3e0
    style OUT fill:#c8e6c9
```

### 5.2 代码实现

```python
class EncoderBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Self-Attention + Add & Norm
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))

        # FFN + Add & Norm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x
```

### 5.3 堆叠 N 层

原始论文用 6 层 Encoder Block 堆叠：

```python
class Encoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, num_heads=8, d_ff=2048):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

---

## 第 6 步：Decoder Block（解码器块）

### 6.1 与 Encoder 的区别

Decoder 多了两个关键机制：

| 机制 | 作用 |
|------|------|
| **Masked Self-Attention** | 生成第 $t$ 个词时，只能看前 $t-1$ 个词，不能"偷看"未来 |
| **Cross-Attention** | Decoder 的 Q 来自自身，K 和 V 来自 Encoder 的输出 |

```mermaid
graph TD
    Y["Decoder 输入<br/>（已生成的词）"] --> MATTN["Masked Self-Attention<br/>只看过去的词"]
    Y --> ADD1["Add"]
    MATTN --> ADD1
    ADD1 --> NORM1["LayerNorm"]

    ENC["Encoder 输出"] --> CROSS["Cross-Attention<br/>Q来自Decoder, K/V来自Encoder"]
    NORM1 --> CROSS
    NORM1 --> ADD2["Add"]
    CROSS --> ADD2
    ADD2 --> NORM2["LayerNorm"]

    NORM2 --> FFN["Feed-Forward"]
    NORM2 --> ADD3["Add"]
    FFN --> ADD3
    ADD3 --> NORM3["LayerNorm"]
    NORM3 --> OUT["输出"]

    style Y fill:#e1f5fe
    style MATTN fill:#f3e5f5
    style CROSS fill:#fce4ec
    style ENC fill:#e8f5e9
    style FFN fill:#e8f5e9
    style OUT fill:#c8e6c9
```

### 6.2 Masked Self-Attention

> [!important] 为什么需要 Mask？
> 训练时用"Teacher Forcing"——把整个目标句子一次性输入 Decoder。但生成第 $t$ 个词时，模型不应看到第 $t+1$ 个词。用 Mask 把"未来"的注意力权重设为 $-\infty$，Softmax 后变 0。

$$
\text{Mask} = \begin{bmatrix} 0 & -\infty & -\infty & \cdots \\ 0 & 0 & -\infty & \cdots \\ 0 & 0 & 0 & \cdots \\ \vdots & & & \ddots \end{bmatrix}
$$

> [!example] 类比
> 运镜小车回放视频做预测：看第 1-3 帧预测第 4 帧，不能偷看第 4 帧的真实画面。Mask 就是把"未来帧"遮住。

### 6.3 Cross-Attention

Decoder 的 Query 来自自身，Key 和 Value 来自 Encoder：

$$
\text{CrossAttn} = \text{softmax}\left(\frac{Q_{dec} K_{enc}^T}{\sqrt{d_k}}\right) V_{enc}
$$

> [!note] Cross-Attention 的物理意义
> Decoder 在问："根据我已经生成的内容（Q），Encoder 的源句子中哪部分最相关（K），给我那些信息（V）。"

### 6.4 代码实现

```python
class DecoderBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.masked_attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attention = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model, d_ff)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None):
        # 1. Masked Self-Attention
        attn_output = self.masked_attention(x)
        x = self.norm1(x + self.dropout(attn_output))

        # 2. Cross-Attention（Q来自Decoder, K/V来自Encoder）
        # 这里简化，实际需要分别传 Q/K/V
        cross_output = self.cross_attention(x)  # 实际应传入 enc_output
        x = self.norm2(x + self.dropout(cross_output))

        # 3. Feed-Forward
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))
        return x
```

---

## 第 7 步：输出层（Linear + Softmax）

### 7.1 Linear

把 Decoder 输出从 $d_{model}$ 维映射到词表大小：

$$
\text{logits} = \text{Linear}(x) \in \mathbb{R}^{L \times V}
$$

### 7.2 Softmax

$$
P(\text{word}_t | \text{context}) = \text{softmax}(\text{logits}_t)
$$

每个位置输出词表上的概率分布，取概率最大的词作为预测。

### 7.3 损失函数

与 [[MLP-DNN完整流程详解]] 和 [[CNN完整流程详解]] 一样，分类任务用 CrossEntropyLoss：

```python
criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)  # 忽略 padding 位置
loss = criterion(logits.view(-1, vocab_size), targets.view(-1))
```

---

## 完整 PyTorch 代码示例

以下是一个简化版 Transformer（可用于简单的序列到序列任务）：

```python
import torch
import torch.nn as nn
import math

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512,
                 num_heads=8, num_layers=6, d_ff=2048, dropout=0.1, max_len=5000):
        super().__init__()

        # Embedding + 位置编码
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # Encoder + Decoder
        self.encoder = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])
        self.decoder = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)
        ])

        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, src):
        x = self.dropout(self.pos_encoding(self.src_embedding(src)))
        for layer in self.encoder:
            x = layer(x)
        return x

    def decode(self, tgt, enc_output):
        x = self.dropout(self.pos_encoding(self.tgt_embedding(tgt)))
        for layer in self.decoder:
            x = layer(x, enc_output)
        return x

    def forward(self, src, tgt):
        enc_output = self.encode(src)
        dec_output = self.decode(tgt, enc_output)
        logits = self.fc_out(dec_output)               # [batch, tgt_len, vocab_size]
        return logits

# === 使用示例 ===
model = Transformer(
    src_vocab_size=10000,   # 源语言词表
    tgt_vocab_size=8000,    # 目标语言词表
    d_model=512,
    num_heads=8,
    num_layers=6
)

src = torch.randint(0, 10000, (4, 20))   # [batch=4, src_len=20]
tgt = torch.randint(0, 8000, (4, 15))    # [batch=4, tgt_len=15]
logits = model(src, tgt)
print(f"输出形状: {logits.shape}")        # [4, 15, 8000]
```

---

## RNN vs Transformer 全面对比

| 对比维度 | RNN | Transformer（本文） |
|----------|-----|-----|
| **处理方式** | 顺序（逐词处理） | 并行（一次处理所有词） |
| **长距离依赖** | 信息随步数衰减 | 任意两词距离恒为 1 |
| **并行计算** | 不可能 | 完全并行 |
| **训练速度** | 慢 | 快（GPU 友好） |
| **梯度问题** | 消失/爆炸 | 残差连接缓解 |
| **位置信息** | 天然有序 | 需要位置编码 |
| **参数量** | 较少 | 较多（多头投影） |
| **内存** | $O(L)$ | $O(L^2)$（注意力矩阵） |

> [!warning] Transformer 的代价
> Self-Attention 的注意力矩阵是 $L \times L$，序列长度翻倍，内存变 4 倍。对于超长序列（如整本书），这是 Transformer 的主要瓶颈。

---

## 维度变化速查表

| 步骤 | 操作 | 输出形状（去掉 batch） |
|------|------|------------------------|
| 输入 | 分词 + Embedding | $[L, 512]$ |
| + 位置编码 | $X + PE$ | $[L, 512]$ |
| Multi-Head Attn | Q/K/V → Attention | $[L, 512]$ |
| Add & Norm | 残差 + LayerNorm | $[L, 512]$ |
| FFN | 512→2048→512 | $[L, 512]$ |
| Add & Norm | 残差 + LayerNorm | $[L, 512]$ |
| × N 层 Encoder | 重复 | $[L, 512]$ |
| Decoder（类似） | Masked Attn + Cross Attn + FFN | $[L, 512]$ |
| Linear | 映射到词表 | $[L, V]$ |
| Softmax | 概率分布 | $[L, V]$ |

---

## 常见陷阱与解决方案

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| 忘记位置编码 | 模型不理解词序 | Attention 无序 | 加入 PositionalEncoding |
| 没加 Mask | 生成时偷看未来 | 没遮住未来位置 | Mask 上三角设为 $-\infty$ |
| 没除 $\sqrt{d_k}$ | Softmax 饱和、不收敛 | 分数过大 | 缩放分数 |
| 用 BatchNorm | 变长序列出错 | 依赖 batch 统计 | 用 LayerNorm |
| 残差维度不匹配 | 报错 | 子层改了维度 | 保持输入输出维度一致 |
| Decoder 没用 Cross-Attention | 变成自回归模型 | 忘了接入 Encoder | Q来自Decoder, K/V来自Encoder |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| Self-Attention | 每个词同时看向所有词，计算关联度后加权求和 |
| Q/K/V | Query=我想问什么, Key=我能答什么, Value=我的内容 |
| 多头注意力 | 多个 Attention 并行，各自关注不同关系 |
| 位置编码 | 给无序的 Attention 注入位置信息 |
| Mask | 遮住"未来"信息，防止偷看 |
| Cross-Attention | Decoder 向 Encoder "提问" |
| Add & Norm | 残差连接 + 层归一化，稳定梯度 |
| FFN | 对每个词独立做非线性变换 |
| Teacher Forcing | 训练时用真实答案作为 Decoder 输入 |
| $O(L^2)$ | 注意力矩阵的内存复杂度 |

---

## 下一步学习

- [[MLP-DNN完整流程详解]] — DNN 基础：线性层、激活函数、反向传播
- [[CNN完整流程详解]] — CNN：卷积、池化、空间特征提取
- [[ViT完整流程详解]] — 把 Transformer 用在图像上：Patch → Token → Transformer
- [[Self-Attention 数学推导]] — 深入 Q/K/V 的数学本质
- [[位置编码详解]] — Sinusoidal vs Learned vs RoPE
- [[BERT vs GPT]] — Encoder-only vs Decoder-only 架构对比
- [[优化器对比]] — SGD、Momentum、Adam 的原理与选择
