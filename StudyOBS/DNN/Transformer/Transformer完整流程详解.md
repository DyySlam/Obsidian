---
tags:
  - 深度学习
  - Transformer
  - 注意力机制
  - NLP
  - 大模型
  - 基础
  - PyTorch
created: 2026-07-22
updated: 2026-07-27
aliases:
  - 注意力机制
  - 自注意力
  - Self-Attention
  - Decoder-Only
  - GPT架构
  - LLaMA架构
---

# Transformer 完整流程详解

> [!abstract] 概述
> 本文以 **"我爱深度学习"** 这句话为例，用实际维度（$d_{model}=512$、8 头、6 层）逐步拆解一个完整的 Transformer 从输入到输出、从训练到更新的全过程。
>
> **本文以主流架构为主**——即 GPT / LLaMA 系列采用的 **Decoder-Only + RoPE + RMSNorm + SwiGLU** 架构。原始论文的 Encoder-Decoder 架构放在最后作为扩展知识。
>
> 建议先阅读 [[MLP-DNN完整流程详解]]、[[反向传播详解]]、[[位置编码详解]]。

---

## 前置知识：RNN 的痛点

### RNN 怎么工作

RNN 按时间步逐词处理，每步依赖上一步的隐藏状态：

$$
h_t = f(W_h \cdot h_{t-1} + W_x \cdot x_t + b)
$$

```mermaid
graph LR
    X1["词1<br/>'我'"] --> R1["RNN<br/>h1"]
    X2["词2<br/>'爱'"] --> R2["RNN<br/>h2"]
    X3["词3<br/>'深'"] --> R3["RNN<br/>h3"]
    R1 -->|h1| R2
    R2 -->|h2| R3
```

### 三大痛点

| 痛点 | 说明 |
|------|------|
| 无法并行 | 必须等前一步算完才能算下一步，GPU 利用率低 |
| 长距离遗忘 | 信息要经过多步传递，开头的信息到结尾就忘了 |
| 梯度消失 | 反向传播时梯度沿时间步连乘，深层 RNN 几乎无法训练 |

> [!example] 类比
> RNN 像一个人逐字读论文，读到第 10 页时第 1 页的内容早就模糊了。而 Transformer 像一个人同时翻开所有页，一眼看到全局。

### Transformer 怎么解决

| RNN 痛点 | Transformer 解法 |
|----------|-----------------|
| 无法并行 | Self-Attention 一步计算所有词的关系，完全并行 |
| 长距离遗忘 | 任意两词距离恒为 1，不存在"远" |
| 梯度消失 | 残差连接 + 归一化，梯度直接流通 |

---

## 主流架构总览

### 当前主流 Transformer 长什么样

GPT、LLaMA、Qwen 等主流大模型都采用 **Decoder-Only** 架构。以下是与原始论文（2017）的关键差异：

| 特性 | 原始 Transformer（2017） | 主流大模型（GPT/LLaMA） |
|------|------------------------|----------------------|
| 整体架构 | Encoder + Decoder | **Decoder-Only** |
| 位置编码 | 正弦/余弦（加法） | **RoPE 旋转位置编码** |
| 归一化 | Post-LayerNorm | **Pre-RMSNorm** |
| FFN 激活 | ReLU | **SwiGLU**（GELU 变体） |
| Norm 方式 | LayerNorm | **RMSNorm**（去掉均值） |

### 完整流程图

```mermaid
flowchart TD
    S0["输入: 我 爱 深 度 学 习<br/>分词 → Token IDs"] --> EMB["Token Embedding<br/>[6, 512]"]

    EMB --> BLOCK1

    subgraph BLOCK1["Decoder Block × 6 层（循环）"]
        N1["Pre-RMSNorm"] --> MHA["Masked Multi-Head Self-Attention<br/>Q/K/V 投影 → RoPE → Causal Mask → 输出投影 W_O"]
        MHA --> ADD1["残差连接"]
        ADD1 --> N2["Pre-RMSNorm"]
        N2 --> FFN["Feed-Forward Network (SwiGLU)<br/>512 → 2048 → 512"]
        FFN --> ADD2["残差连接"]
    end

    BLOCK1 -->|重复 6 次| BLOCK1
    BLOCK1 --> FINAL_NORM["Final RMSNorm"]
    FINAL_NORM --> LIN["Linear 输出投影<br/>512 → 50000 (词表大小)"]
    LIN --> SOFTMAX["Softmax → 概率"]
    SOFTMAX --> LOSS["CrossEntropyLoss<br/>预测下一个词"]
    LOSS --> BACK["反向传播 → 更新所有参数"]

    style S0 fill:#e1f5fe
    style EMB fill:#e1f5fe
    style MHA fill:#f3e5f5
    style FFN fill:#e8f5e9
    style LIN fill:#fff3e0
    style LOSS fill:#fce4ec
    style BACK fill:#c8e6c9
```

### 实际维度参数

本文用一个具体例子贯穿全文：

| 配置项 | 值 | 说明 |
|--------|-----|------|
| $L$ | 6 | 句子长度（"我 爱 深 度 学 习"） |
| $d_{model}$ | 512 | 模型隐藏维度 |
| $h$（num_heads） | 8 | 注意力头数 |
| $d_k = d_v$ | 64 | 每个头的维度（512/8） |
| $d_{ff}$ | 2048 | FFN 中间层维度 |
| $N$（num_layers） | 6 | Decoder Block 层数 |
| $V$（vocab_size） | 50000 | 词表大小 |

---

## 第 0 步：数据预处理

### 0.1 分词（Tokenization）

用 BPE（Byte Pair Encoding）把句子切成 Token，再映射到词表索引：

```
"我爱深度学习" → ["我", "爱", "深", "度", "学", "习"] → [12, 87, 203, 45, 89, 156]
```

> [!note] BPE 分词
> BPE 提前在语料上统计高频子词组合，生成固定的词表。分词时按最长匹配切分。词表一旦确定就不再更改，是模型的固定组成部分。

### 0.2 Token Embedding

把词表索引转成稠密向量：

$$
X = \text{Embedding}(\text{token\_ids}) \in \mathbb{R}^{L \times d_{model}}
$$

| 变量 | 形状 | 说明 |
|------|------|------|
| token_ids | $[6]$ | 6 个词的索引 |
| Embedding 矩阵 | $[50000, 512]$ | 可学习参数 |
| $X$（输出） | $[6, 512]$ | 6 个词，每个 512 维向量 |

> [!example] 类比
> Embedding 就像给每个词分配一张"身份证"——上面有 512 个数字描述这个词的语义特征。语义相近的词，身份证上的数字也相近。

**权重初始化**：Embedding 矩阵通常用正态分布 $\mathcal{N}(0, 0.02)$ 初始化（GPT 标准），有些模型会乘以 $d_{model}^{-1/2}$ 做缩放。

> [!note] 位置编码在哪？
> 原始 Transformer 在此步骤把位置编码**加**到 Embedding 上。但主流大模型（GPT/LLaMA）改用 RoPE，它不是预处理步骤，而是在 Attention 内部对 Q 和 K 做旋转变换。详见下方第 1.4 节。

---

## 第 1 层：Masked Multi-Head Self-Attention

这是 Transformer 的核心层，分 7 个子步骤拆解。

### 1.1 Pre-RMSNorm（前置归一化）

【每个词的512维向量单独归一化】
主流架构在送入 Attention 之前先做归一化（Pre-Norm），而不是原始论文的 Post-Norm。

**RMSNorm**（Root Mean Square Normalization）比 LayerNorm 更简洁——不减均值，只除以均方根：

$$
\text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

| 对比   | LayerNorm（原始）   | RMSNorm（主流） |
| ---- | --------------- | ----------- |
| 减均值  | $\checkmark$    | $\times$    |
| 除标准差 | $\checkmark$    | 除均方根        |
| 参数   | $\gamma, \beta$ | 只有 $\gamma$ |
| 计算量  | 较大              | 较小（少算均值）    |

> [!note] 为什么 Pre-Norm 比 Post-Norm 好？
> Post-Norm（先算子层再归一化）在深层网络中梯度不稳定。Pre-Norm（先归一化再算子层）让梯度可以直接通过残差路径传播到任意层，训练更稳定。GPT-2 之后几乎所有大模型都用 Pre-Norm。

**实际维度**：

| 步骤 | 形状 | 说明 |
|------|------|------|
| 输入 $x$ | $[6, 512]$ | 6 个词的 Embedding |
| RMSNorm 参数 $\gamma$ | $[512]$ | 可学习缩放系数 |
| 输出 | $[6, 512]$ | 归一化后的表示 |

**权重初始化**：$\gamma$ 初始化为全 1（即初始时不做缩放）。$\epsilon$ 取 $10^{-6}$。

### 1.2 Q/K/V 投影

把输入投影成 Query、Key、Value 三个矩阵：

$$
Q = x_{norm} W_Q, \quad K = x_{norm} W_K, \quad V = x_{norm} W_V
$$

| 参数 | 形状 | 说明 |
|------|------|------|
| $W_Q$ | $[512, 512]$ | Query 投影矩阵 |
| $W_K$ | $[512, 512]$ | Key 投影矩阵 |
| $W_V$ | $[512, 512]$ | Value 投影矩阵 |
| $Q, K, V$ | $[6, 512]$ | 投影后的矩阵 |

> [!example] Q/K/V 的含义
> - **Query（查询）**：每个词在问"我需要关注哪些词？"
> - **Key（键）**：每个词在说"我能提供什么信息"
> - **Value（值）**：每个词的实际内容
>
> 类比图书馆查资料：Query = 你输入的搜索关键词，Key = 书架上每本书的标题标签，Value = 书的实际内容。搜索关键词和标题标签越匹配，你越会去读那本书的内容。

**权重初始化**：$W_Q, W_K, W_V$ 用正态分布 $\mathcal{N}(0, 0.02)$ 初始化。偏置 $b_Q = b_K = b_V = 0$（主流模型通常不用偏置）。

### 1.3 拆分多头

把 512 维拆成 8 个头，每个头 64 维，8 个头并行计算：

| 步骤 | 形状 | 说明 |
|------|------|------|
| $Q$ 重塑 | $[6, 8, 64]$ | 6 个位置 × 8 个头 × 64 维 |
| 转置 | $[8, 6, 64]$ | 把头维度提前，8 个头并行 |

> [!note] 为什么要拆多头？
> 单个 Attention 只能学一种关系。8 个头各看 64 维，可以并行关注不同方面——头 1 看主谓关系，头 2 看修饰关系，头 3 看指代关系……最后在输出投影时融合。

### 1.4 RoPE：旋转位置编码

#### 问题：Attention 不知道词序

> [!important] Attention 是"位置盲"的
> Self-Attention 计算 $Q K^T$ 时只看词的内容，不看位置。"我爱深度学习"和"学习深度爱我"对 Attention 来说**完全一样**！必须把位置信息注入进去。

#### 旧方案 vs RoPE 的思路

| 方案 | 做法 | 问题/优势 |
|------|------|----------|
| **旧方案**（原始 Transformer） | 把位置编码**加**到 Embedding 上 | 位置信息经过 $W_Q, W_K$ 线性投影后被"稀释" |
| **RoPE** | 不碰 Embedding，在 Q/K 算好之后**旋转**它们 | 位置信息直接出现在 $Q \cdot K^T$ 的点积中 |

#### 用 2D 旋转理解核心原理

先简化到最简单的情况：假设每个头只有 2 维（实际是 64 维）。把 Q 的两个维度 $(q_0, q_1)$ 看作 2D 平面上的一个点。

**根据词的位置旋转一个角度**——位置越靠后，转得越多：

| 词 | 位置 $m$ | 旋转角度 $m\theta$ | 直觉 |
|----|---------|---------------------|------|
| 我 | 0 | $0$ | 不转，指向原方向 |
| 爱 | 1 | $\theta$ | 转 1 格 |
| 深 | 2 | $2\theta$ | 转 2 格 |
| 度 | 3 | $3\theta$ | 转 3 格 |
| 学 | 4 | $4\theta$ | 转 4 格 |
| 习 | 5 | $5\theta$ | 转 5 格 |

旋转操作就是标准的 2D 旋转矩阵：

$$
\begin{bmatrix} q'_0 \\ q'_1 \end{bmatrix} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} q_0 \\ q_1 \end{bmatrix}
$$

> [!example] 类比：时钟指针
> 想象每个词手持一根指针。"我"的指针指向 12 点（不转），"爱"转一格，"深"转两格……位置越靠后指针转得越多。当"爱"（位置 1）去查询"我"（位置 0）时，两根指针的**夹角**就是 $\theta$——这个夹角编码了它们的**相对距离**。

#### 为什么旋转能编码相对位置？

这是 RoPE 最精妙的地方。当 Q 在位置 $m$、K 在位置 $n$ 时：

- Q 旋转了 $m\theta$
- K 旋转了 $n\theta$
- 它们的点积 $Q_m \cdot K_n$ 取决于**夹角** $(m - n)\theta$

数学上，旋转矩阵满足 $R_m^T R_n = R_{n-m}$（旋转的合成律），所以：

$$
\langle R_m q, \; R_n k \rangle = q^T R_{n-m} k
$$

**结果只取决于相对距离 $n - m$，与绝对位置无关。** 不管"爱"在第 1 个位置还是第 100 个位置，只要它和"我"的距离是 1，Attention 分数就一样。

> [!tip] 这正是我们想要的
> "我爱猫"中"爱"→"我"的关系，和"你爱猫"中"爱"→"你"的关系，本质上是一样的（都是动词看主语）。相对位置编码让模型学到的是这种**关系模式**，而不是死记绝对位置。

#### 扩展到 64 维：多频率设计

实际每个头有 64 维。把 64 维**两两配对**，得到 32 个 2D 平面，每个平面用不同的频率独立旋转：

$$
\theta_i = 10000^{-2i/d_k}, \quad i = 0, 1, \ldots, 31
$$

| 维度对 | 频率 $\theta_i$ | 旋转速度 | 擅长 |
|--------|----------------|----------|------|
| 第 0 对 | $\theta_0 = 1$ | 最快：每位置转 1 弧度 | 区分相邻词（位置 1 vs 2） |
| 第 1 对 | $\theta_1 \approx 0.74$ | 较快 | 短距离关系 |
| ... | ... | ... | ... |
| 第 31 对 | $\theta_{31} \approx 0.001$ | 最慢：1000 个位置才转 1 弧度 | 区分远距离词（位置 1 vs 5000） |

> [!note] 为什么需要多频率？
> 只用一个频率就像只有一把尺子——要么刻度太粗（量不了毫米），要么刻度太细（量不了米）。32 个频率就像 32 把不同精度的尺子叠加——高频对量近距离（"爱"和"深"隔了几个词），低频对量远距离（"我"和"习"隔了多远），合在一起既有细粒度又有粗粒度的位置感知。

#### RoPE 只作用于 Q 和 K

> [!important] V 不需要旋转
> RoPE 只旋转 Q 和 K，**不旋转 V**。因为位置信息只需要出现在打分环节（$Q \cdot K^T$）。V 是被加权求和的"内容"，它本身不需要知道自己在哪个位置——就像考试阅卷时，老师只需要知道题目和答案的对应关系（Q 和 K 的匹配），不需要知道答案本身写在第几页（V 的位置）。

#### 实际维度

| 步骤 | 形状 | 说明 |
|------|------|------|
| 拆分多头后的 Q | $[8, 6, 64]$ | 8 头 × 6 词 × 64 维 |
| 应用 RoPE（Q 和 K） | $[8, 6, 64]$ | 32 对维度各自旋转，形状不变 |
| V（不旋转） | $[8, 6, 64]$ | 保持原样 |

#### 代码实现

```python
class RoPE(nn.Module):
    def __init__(self, d_k, max_len=5000):
        super().__init__()
        # 计算每个维度对的频率: theta_i = 10000^(-2i/d_k)
        freqs = 1.0 / (10000 ** (torch.arange(0, d_k, 2).float() / d_k))  # [32]
        positions = torch.arange(max_len).float()  # [max_len]
        # 每个位置每个维度对的角度: m * theta_i
        angles = positions.unsqueeze(1) * freqs.unsqueeze(0)  # [max_len, 32]
        # 预计算 cos/sin（不学习，固定值）
        self.register_buffer('cos', torch.cos(angles))
        self.register_buffer('sin', torch.sin(angles))

    def forward(self, x):
        # x: [batch, heads, seq_len, d_k]
        seq_len = x.size(-2)
        cos = self.cos[:seq_len]  # [seq_len, 32]
        sin = self.sin[:seq_len]
        x1 = x[..., 0::2]  # 偶数维 [batch, heads, seq_len, 32]
        x2 = x[..., 1::2]  # 奇数维
        # 2D 旋转: [x1, x2] → [x1*cos - x2*sin, x1*sin + x2*cos]
        rotated = torch.stack([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1).flatten(-2)
        return rotated
```

> [!note] RoPE 不增加参数
> RoPE 的 cos/sin 是**固定计算**的（不需要学习），只需预计算并存储。它是一个无参数的数学变换，不像 Embedding 那样需要训练。

### 1.5 Causal Mask（因果掩码）

> [!important] 为什么需要 Mask？
> 训练时整个句子一次性输入，但生成第 $t$ 个词时模型**不能偷看第 $t+1$ 个词及之后的内容**。Causal Mask 把"未来"位置的注意力分数设为 $-\infty$，Softmax 后变 0。

**Mask 矩阵**（$6 \times 6$ 上三角）：

$$
\text{Mask} = \begin{bmatrix}
0 & -\infty & -\infty & -\infty & -\infty & -\infty \\
0 & 0 & -\infty & -\infty & -\infty & -\infty \\
0 & 0 & 0 & -\infty & -\infty & -\infty \\
0 & 0 & 0 & 0 & -\infty & -\infty \\
0 & 0 & 0 & 0 & 0 & -\infty \\
0 & 0 & 0 & 0 & 0 & 0
\end{bmatrix}
$$

| Mask 元素 | Softmax 后 | 含义 |
|-----------|-----------|------|
| 0 | 正常权重 | 允许关注 |
| $-\infty$ | 0 | 禁止关注（遮住未来） |

**Padding Mask（填充掩码）**

除了 Causal Mask，还需要 Padding Mask。因为一个 batch 中不同句子长度不同，短的句子用 `<PAD>` 填充。Padding Mask 把填充位置的分数也设为 $-\infty$：

```python
# 假设 batch 中有两个句子: "我爱深度学习" (6词) 和 "你好" (2词 + 4个PAD)
# Padding Mask: [0, 0, 0, 0, 0, 0] 和 [0, 0, -inf, -inf, -inf, -inf]
# 最终 Mask = Causal Mask + Padding Mask
```

> [!example] 类比
> Causal Mask 就像考试时用纸盖住后面的题目——你只能看到当前和之前的题，不能偷看后面。Padding Mask 就像跳过空白答题卡——那些不存在的题目不需要关注。

### 1.6 Scaled Dot-Product Attention

对每个头（8 个头并行）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + \text{Mask}\right) V
$$

分步拆解（以单个头为例，$d_k = 64$）：

| 步骤        | 公式                      | 形状        | 说明                  |
| --------- | ----------------------- | --------- | ------------------- |
| 1. 打分     | $S = Q K^T$             | $[6, 6]$  | 每个词对其他词的匹配分         |
| 2. 缩放     | $S = S / \sqrt{64}$     | $[6, 6]$  | 防止分数过大导致 Softmax 饱和 |
| 3. 加 Mask | $S = S + \text{Mask}$   | $[6, 6]$  | 遮住未来位置              |
| 4. 归一化    | $A = \text{softmax}(S)$ | $[6, 6]$  | 分数变概率（每行和为 1）       |
| 5. 加权求和   | $O = A V$               | $[6, 64]$ | 按权重融合所有词的 Value     |

> [!important] 为什么除以 $\sqrt{d_k}$？
> 当 $d_k = 64$ 时，$Q K^T$ 是 64 个乘积的累加。假设 Q 和 K 的每个元素均值为 0、方差为 1，则 $QK^T$ 的方差约为 $d_k = 64$，标准差为 $\sqrt{64} = 8$。除以 $\sqrt{d_k}$ 让方差回到 1 左右，避免 Softmax 进入梯度饱和区。

**注意力矩阵的物理意义**：

以"我爱深度学习"为例，$6 \times 6$ 的注意力矩阵（Causal Mask 后）：

```mermaid
graph LR
    subgraph 注意力矩阵["注意力权重（Causal Mask 后）"]
        direction TB
        R0["我 → 我: 1.0<br/>（只看自己）"]
        R1["爱 → 我: 0.6, 爱: 0.4<br/>（主要看'我'）"]
        R2["深 → 我: 0.2, 爱: 0.5, 深: 0.3<br/>（主要看'爱'）"]
        R3["度 → ... 深度相关"]
        R4["学 → ... 综合前文"]
        R5["习 → ... 综合前文"]
    end
```

### 1.7 输出投影 $W_O$（Concat + Linear）

8 个头的输出拼接后，通过输出投影矩阵 $W_O$ 融合：

| 步骤 | 形状 | 说明 |
|------|------|------|
| 各头输出 $O_i$ | $[8, 6, 64]$ | 8 个头各自的结果 |
| 拼接 Concat | $[6, 512]$ | 8 × 64 = 512 维 |
| 输出投影 $W_O$ | $[512, 512]$ | 可学习参数 |
| 最终输出 | $[6, 512]$ | 融合所有头的信息 |

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_8) \; W_O
$$

> [!important] 输出投影 $W_O$ 的作用
> 8 个头各算各的，但它们的输出需要**融合**成一个统一的表示。$W_O$ 就是这个融合器——它学习如何把 8 个不同视角的信息重新组合。没有 $W_O$，多头就是 8 个互不相干的结果拼在一起，没有意义。
>
> 类比：8 个评审员各自打分后，需要一个"汇总委员会"把所有人的意见综合成最终结论——$W_O$ 就是这个汇总委员会。

**权重初始化**：$W_O$ 用正态分布 $\mathcal{N}(0, 0.02)$ 初始化。

### 1.8 残差连接

$$
x_{out} = x + \text{Dropout}(\text{MultiHead}(\text{RMSNorm}(x)))
$$

注意 Pre-Norm 架构中，残差路径连接的是**归一化前的输入**，而不是归一化后的：

```mermaid
graph LR
    X["输入 x<br/>[6, 512]"] --> NORM["RMSNorm"]
    NORM --> MHA["Multi-Head Attention"]
    MHA --> DROP["Dropout"]
    X --> ADD["加"]
    DROP --> ADD
    ADD --> OUT["x + Attn(RMSNorm(x))<br/>[6, 512]"]

    style X fill:#e1f5fe
    style NORM fill:#fff3e0
    style MHA fill:#f3e5f5
    style ADD fill:#e8f5e9
    style OUT fill:#e8f5e9
```

> [!note] 残差连接的作用
> 让梯度可以直接"跳过"子层传播。没有残差连接，6 层 Transformer 的梯度在反向传播时会逐层衰减（参考 [[反向传播详解]]）。有了残差，梯度有一条高速公路直达底层。

---

## 第 2 层：Feed-Forward Network（SwiGLU）

【Pre-RMSNorm前置归一化，单独的训练参数$\gamma$】

### 2.1主流激活函数：SwiGLU

原始 Transformer 用 ReLU：$\text{FFN}(x) = \max(0, xW_1 + b_1) W_2 + b_2$

主流大模型（LLaMA）用 **SwiGLU**（Swish-Gated Linear Unit）：

$$
\text{SwiGLU}(x) = \text{Swish}(x W_{gate}) \otimes (x W_{up}) \; W_{down}
$$

其中 $\text{Swish}(x) = x \cdot \sigma(x) = x \cdot \frac{1}{1 + e^{-x}}$，$\otimes$ 是逐元素乘法。

| 参数 | 形状 | 说明 |
|------|------|------|
| $W_{gate}$ | $[512, 2048]$ | 门控投影 |
| $W_{up}$ | $[512, 2048]$ | 上投影 |
| $W_{down}$ | $[2048, 512]$ | 下投影 |
| 输出 | $[6, 512]$ | 与输入同维 |

> [!example] SwiGLU 怎么工作
> SwiGLU 把输入分成两路：
> - 一路 $x W_{gate}$ 经过 Swish 激活——作为"门"，决定哪些信息通过
> - 一路 $x W_{up}$ 不激活——作为"内容"，实际要传递的信息
> - 两路逐元素相乘——门控制内容的通过量
> - 最后用 $W_{down}$ 投影回原维度
>
> 类比：你在图书馆找资料，$W_{up}$ 是所有书的标题列表（全部内容），$W_{gate}$ 经 Swish 后像一个"筛选器"（哪些书值得细读），两者相乘 = 只保留被筛选过的书，再整理成一份摘要。

### 2.2 SwiGLU vs ReLU

| 特性 | ReLU | SwiGLU |
|------|------|--------|
| 有无门控 | 无 | 有门控机制 |
| 负值处理 | 直接截断为 0 | 平滑过渡（Swish） |
| 梯度 | 神经元可能"死亡" | 更平滑、不易死亡 |
| 参数量 | 2 个矩阵 | 3 个矩阵（多一个门控） |

### 2.3 残差连接

Dropout就是$W_{down}$。

与 Attention 层一样，FFN 也有残差连接：

$$
x_{out} = x + \text{Dropout}(\text{SwiGLU}(\text{RMSNorm}(x)))
$$

**权重初始化**：$W_{gate}, W_{up}, W_{down}$ 用正态分布 $\mathcal{N}(0, 0.02)$ 初始化。LLaMA 中 FFN 的中间维度 $d_{ff}$ 通常设为 $\frac{2}{3} \times 4 \times d_{model} \approx 1365$（为了保持与 ReLU FFN 相同的总参数量），但本文为了简化用 2048。

---

## 堆叠 N 层

一个 Decoder Block = (Pre-RMSNorm → Masked MHA → Residual) + (Pre-RMSNorm → SwiGLU FFN → Residual)

6 层堆叠：

```mermaid
graph TD
    X["输入 [6, 512]"] --> L1["Block 1<br/>Attn + FFN"]
    L1 --> L2["Block 2<br/>Attn + FFN"]
    L2 --> L3["Block 3<br/>Attn + FFN"]
    L3 --> L4["Block 4<br/>Attn + FFN"]
    L4 --> L5["Block 5<br/>Attn + FFN"]
    L5 --> L6["Block 6<br/>Attn + FFN"]
    L6 --> FN["Final RMSNorm"]

    style X fill:#e1f5fe
    style L1 fill:#f3e5f5
    style L2 fill:#f3e5f5
    style L3 fill:#f3e5f5
    style L4 fill:#f3e5f5
    style L5 fill:#f3e5f5
    style L6 fill:#f3e5f5
    style FN fill:#fff3e0
```

每一层的形状始终是 $[6, 512]$——输入和输出维度完全一致，这是残差连接的前提。

---

## 输出层

### Final RMSNorm

最后一层 Block 的输出先经过 Final RMSNorm：

$$
x_{final} = \text{RMSNorm}(x_{L6})
$$

| 步骤 | 形状 |
|------|------|
| 最后一层输出 | $[6, 512]$ |
| Final RMSNorm | $[6, 512]$ |

### Linear（输出投影）

把 512 维映射到词表大小 50000：

$$
\text{logits} = x_{final} \cdot W_{out}^T + b_{out}
$$

| 参数 | 形状 | 说明 |
|------|------|------|
| $W_{out}$ | $[50000, 512]$ | 输出投影矩阵 |
| $b_{out}$ | $[50000]$ | 偏置（有些模型不用） |
| logits | $[6, 50000]$ | 每个位置对所有词的打分 |

> [!important] 权重共享（Weight Tying）
> 很多模型（GPT-2、LLaMA）让输出投影矩阵 $W_{out}$ 和 Token Embedding 矩阵**共享权重**（$W_{out} = \text{Embedding}$）。因为"从词到向量"和"从向量到词"是互逆过程，共享权重既减少参数量又能提升效果。
> 共享权重之后，则求导求梯度之后同时作用。
>
> 如果不共享，$W_{out}$ 用正态分布 $\mathcal{N}(0, 0.02)$ 初始化。

### Softmax

$$
P(\text{word}_t | \text{context}) = \text{softmax}(\text{logits}_t)
$$

每个位置输出词表上的概率分布，取概率最大的词作为预测。

### 预测目标

本例中，模型的预测任务是**预测下一个词**：

| 输入位置 | 当前词 | 预测目标（下一个词） |
|----------|--------|---------------------|
| 1 | 我 | 爱 |
| 2 | 爱 | 深 |
| 3 | 深 | 度 |
| 4 | 度 | 学 |
| 5 | 学 | 习 |
| 6 | 习 | `<EOS>`（结束符） |

> [!note] 自回归生成
> 训练时整个句子一次性输入（Teacher Forcing），Mask 保证每个位置只看前面的词。推理时逐词生成——每生成一个词就把它加到输入中，再预测下一个。

---

## 损失计算与反向传播

### 损失函数

用 CrossEntropyLoss（与 [[MLP-DNN完整流程详解]] 一致）：

$$
L = -\frac{1}{L} \sum_{t=1}^{L} \log P(\text{word}_{t+1} | \text{context}_t)
$$

```python
# logits: [batch, seq_len, vocab_size]
# targets: [batch, seq_len]  ← 向左移一位
criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
loss = criterion(logits[:, :-1, :].reshape(-1, vocab_size),  # 预测（去掉最后一位）
                 targets[:, 1:].reshape(-1))                   # 真实标签（去掉第一位）
```

### 反向传播链路

```mermaid
graph TD
    LOSS["Loss<br/>标量"] --> |dL/d_logits| SOFTMAX_GRAD["Softmax 反向<br/>[6, 50000]"]
    SOFTMAX_GRAD --> LIN_GRAD["Linear W_out 反向<br/>梯度传到 [6, 512]"]
    LIN_GRAD --> FNORM_GRAD["Final RMSNorm 反向"]
    FNORM_GRAD --> BLOCK6["Block 6 反向传播"]
    BLOCK6 --> |FFN 梯度| FFN6["SwiGLU W_gate/W_up/W_down<br/>计算梯度"]
    BLOCK6 --> |Attn 梯度| ATTN6["W_Q/W_K/W_V/W_O<br/>计算梯度"]
    BLOCK6 --> BLOCK5["Block 5 反向"]
    BLOCK5 --> BLOCK4["Block 4 ..."]
    BLOCK4 --> BLOCK3["Block 3 ..."]
    BLOCK3 --> BLOCK2["Block 2 ..."]
    BLOCK2 --> BLOCK1["Block 1 ..."]
    BLOCK1 --> EMB_GRAD["Embedding 反向<br/>更新词向量"]

    style LOSS fill:#fce4ec
    style FFN6 fill:#e8f5e9
    style ATTN6 fill:#f3e5f5
    style EMB_GRAD fill:#e1f5fe
```

> [!note] 反向传播的关键
> 每一层都有 4 组权重需要更新（$W_Q, W_K, W_V, W_O$）+ 3 组 FFN 权重（$W_{gate}, W_{up}, W_{down}$）+ 2 组 RMSNorm 参数（$\gamma$）。梯度通过残差连接高效地从输出层传到输入层，不需要像 RNN 那样逐时间步连乘。

### 参数更新

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1)

# 训练循环
for batch in dataloader:
    logits = model(input_ids)          # 前向传播
    loss = criterion(logits, targets)  # 计算损失
    loss.backward()                    # 反向传播（自动计算所有梯度）
    optimizer.step()                   # 更新参数
    optimizer.zero_grad()              # 清空梯度
```

---

## 所有可学习参数汇总

### 单层 Decoder Block 参数

| 组件 | 参数 | 形状 | 参数量 |
|------|------|------|--------|
| **Attention** | $W_Q$ | $[512, 512]$ | 262,144 |
| | $W_K$ | $[512, 512]$ | 262,144 |
| | $W_V$ | $[512, 512]$ | 262,144 |
| | $W_O$（输出投影） | $[512, 512]$ | 262,144 |
| **FFN (SwiGLU)** | $W_{gate}$ | $[512, 2048]$ | 1,048,576 |
| | $W_{up}$ | $[512, 2048]$ | 1,048,576 |
| | $W_{down}$ | $[2048, 512]$ | 1,048,576 |
| **RMSNorm ×2** | $\gamma_1$ | $[512]$ | 512 |
| | $\gamma_2$ | $[512]$ | 512 |
| **单层合计** | | | **4,195,328** |

### 全模型参数

| 组件 | 参数量 | 说明 |
|------|--------|------|
| Token Embedding | $50000 \times 512 = 25,600,000$ | 词表 × 模型维度 |
| 6 层 Decoder Block | $6 \times 4,195,328 = 25,171,968$ | 每层约 420 万 |
| Final RMSNorm | 512 | 最后一层归一化 |
| 输出投影 $W_{out}$ | $50000 \times 512 = 25,600,000$ | 映射到词表 |
| **总计** | **≈ 76,372,480** | **约 7637 万参数** |

> [!tip] 如果共享 Embedding 和输出投影
> 让 $W_{out} = \text{Embedding}^T$，则总参数量减少 $25,600,000$，变为 **≈ 50,772,480（约 5077 万）**。GPT-2 和 LLaMA 都使用权重共享。

### 权重初始化策略汇总

| 参数 | 初始化方式 | 原因 |
|------|-----------|------|
| Token Embedding | $\mathcal{N}(0, 0.02)$ | 方差小，防止初始嵌入过大 |
| $W_Q, W_K, W_V, W_O$ | $\mathcal{N}(0, 0.02)$ | GPT 标准初始化 |
| $W_{gate}, W_{up}, W_{down}$ | $\mathcal{N}(0, 0.02)$ | 与 Attention 一致 |
| RMSNorm $\gamma$ | 全 1 | 初始时不做额外缩放 |
| 输出投影 $W_{out}$ | 与 Embedding 共享 或 $\mathcal{N}(0, 0.02)$ | 权重共享时不单独初始化 |
| RoPE cos/sin | 固定计算 | 不需要学习 |

> [!important] 为什么都用 0.02 的方差？
> 如果初始化方差太大，信号在多层传递后会爆炸；太小会消失。0.02 是 GPT-2 系列验证过的经验值，配合残差连接，信号在 6 层网络中能稳定传播。更深层的模型（如 70 层）还会用更精细的初始化（如 scaled init）。

---

## 完整 PyTorch 代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * x / rms

class RoPE(nn.Module):
    def __init__(self, d_k, max_len=5000):
        super().__init__()
        freqs = 1.0 / (10000 ** (torch.arange(0, d_k, 2).float() / d_k))
        positions = torch.arange(max_len).float()
        angles = positions.unsqueeze(1) * freqs.unsqueeze(0)
        self.register_buffer('cos', torch.cos(angles))
        self.register_buffer('sin', torch.sin(angles))

    def forward(self, x):
        # x: [batch, heads, seq_len, d_k]
        seq_len = x.size(-2)
        cos = self.cos[:seq_len]  # [seq_len, d_k/2]
        sin = self.sin[:seq_len]
        x1 = x[..., 0::2]  # 偶数维
        x2 = x[..., 1::2]  # 奇数维
        rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return rotated.flatten(-2)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 64
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)  # 输出投影
        self.rope = RoPE(self.d_k)

    def forward(self, x, mask=None):
        batch, seq_len, _ = x.shape
        # Q/K/V 投影 + 拆分多头
        Q = self.W_Q(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # Q, K, V: [batch, heads, seq_len, d_k]

        # RoPE 旋转（只对 Q 和 K）
        Q = self.rope(Q)
        K = self.rope(K)

        # Attention 分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores: [batch, heads, seq_len, seq_len]

        # Causal Mask
        if mask is not None:
            scores = scores + mask  # mask 中 -inf 位置变 -inf

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)  # [batch, heads, seq_len, d_k]

        # 拼接 + 输出投影
        context = context.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.W_O(context)  # [batch, seq_len, d_model]

class SwiGLU(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.W_gate = nn.Linear(d_model, d_ff, bias=False)
        self.W_up = nn.Linear(d_model, d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        gate = F.silu(self.W_gate(x))  # Swish 激活
        up = self.W_up(x)
        return self.W_down(gate * up)

class DecoderBlock(nn.Module):
    def __init__(self, d_model=512, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        # Pre-Norm: 归一化在子层之前
        self.norm1 = RMSNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-RMSNorm + Attention + Residual
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        # Pre-RMSNorm + FFN + Residual
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x

class GPTModel(nn.Module):
    def __init__(self, vocab_size=50000, d_model=512, num_heads=8,
                 num_layers=6, d_ff=2048, max_len=5000, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # 权重共享: 输出投影 = Embedding 的转置
        self.lm_head.weight = self.token_embedding.weight
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, token_ids):
        batch, seq_len = token_ids.shape
        # 生成 Causal Mask
        mask = torch.full((seq_len, seq_len), float('-inf'))
        mask = torch.triu(mask, diagonal=1)  # 上三角为 -inf
        mask = mask.to(token_ids.device)

        x = self.token_embedding(token_ids)  # [batch, seq_len, d_model]
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_norm(x)
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]
        return logits

# === 使用示例 ===
model = GPTModel(vocab_size=50000, d_model=512, num_heads=8, num_layers=6)
input_ids = torch.tensor([[12, 87, 203, 45, 89, 156]])  # "我爱深度学习"
logits = model(input_ids)
print(f"输出形状: {logits.shape}")  # [1, 6, 50000]
print(f"总参数量: {sum(p.numel() for p in model.parameters()):,}")  # ~50,772,480
```

---

## 维度变化速查表

以 $L=6, d_{model}=512, h=8, d_k=64, d_{ff}=2048$ 为例：

| 步骤 | 操作 | 形状（去掉 batch） |
|------|------|---------------------|
| 输入 | Token IDs | $[6]$ |
| Embedding | 查表 | $[6, 512]$ |
| **Decoder Block ×6** | | |
| Pre-RMSNorm | 归一化 | $[6, 512]$ |
| Q/K/V 投影 | 线性变换 | $[6, 512]$ → 拆头 $[8, 6, 64]$ |
| RoPE | 旋转 Q/K | $[8, 6, 64]$ |
| $QK^T$ | 打分 | $[8, 6, 6]$ |
| $+\sqrt{d_k}$ + Mask | 缩放 + 遮掩 | $[8, 6, 6]$ |
| Softmax | 归一化 | $[8, 6, 6]$ |
| $\times V$ | 加权求和 | $[8, 6, 64]$ → 拼接 $[6, 512]$ |
| $W_O$ | 输出投影 | $[6, 512]$ |
| + 残差 | $x + \text{Attn}$ | $[6, 512]$ |
| Pre-RMSNorm | 归一化 | $[6, 512]$ |
| SwiGLU FFN | 512→2048→512 | $[6, 512]$ |
| + 残差 | $x + \text{FFN}$ | $[6, 512]$ |
| **输出** | | |
| Final RMSNorm | 归一化 | $[6, 512]$ |
| Linear (LM Head) | 映射到词表 | $[6, 50000]$ |
| Softmax | 概率分布 | $[6, 50000]$ |

---

## 主流 vs 原始 Transformer 对比

| 维度 | 原始 Transformer（2017） | 主流大模型（GPT/LLaMA） |
|------|------------------------|----------------------|
| 整体架构 | Encoder + Decoder | Decoder-Only |
| 位置编码 | Sinusoidal（加法） | RoPE（旋转） |
| 归一化方式 | LayerNorm | RMSNorm |
| 归一化位置 | Post-Norm（子层之后） | Pre-Norm（子层之前） |
| FFN 激活 | ReLU | SwiGLU |
| FFN 参数 | 2 个矩阵 | 3 个矩阵 |
| Mask | Causal + Padding | Causal + Padding |
| 输出投影 $W_O$ | 有 | 有 |
| 权重共享 | 无 | Embedding = LM Head |

---

## 扩展知识：原始 Encoder-Decoder 架构

原始 2017 年论文的 Transformer 是 **Encoder + Decoder** 架构，用于机器翻译。虽然现在大模型很少用这种架构，但理解它有助于理解 Cross-Attention 等概念。

### 架构区别

```mermaid
graph TD
    subgraph 原始["原始 Transformer（翻译任务）"]
        SRC["源语言<br/>'我爱深度学习'"] --> ENC["Encoder × 6<br/>Self-Attention（无 Mask）"]
        ENC --> CROSS["Decoder Cross-Attention<br/>Q=Decoder, K/V=Encoder"]
        TGT["目标语言<br/>'I love deep learning'"] --> DEC["Decoder × 6<br/>Masked Self-Attention + Cross-Attention"]
        DEC --> OUT["输出"]
    end

    subgraph 主流["主流 Decoder-Only"]
        INPUT["输入<br/>'我爱深度学习'"] --> DL["Decoder × 6<br/>Masked Self-Attention（无 Cross）"]
        DL --> OUT2["输出"]
    end
```

### Encoder Block

Encoder 的 Self-Attention **没有 Causal Mask**——每个词可以看到所有词（包括未来）。

Encoder只有自注意力机制，Decoder有交叉注意力机制Cross-Attention。

Encoder Block 结构：
- Self-Attention（无 Mask）→ Add & Norm → FFN → Add & Norm

### Decoder Block

Decoder 比主流架构多一个 **Cross-Attention** 层：

| 子层 | Q 来源 | K/V 来源 | 作用 |
|------|--------|---------|------|
| Masked Self-Attention | Decoder 自身 | Decoder 自身 | 已生成内容之间互相关注 |
| **Cross-Attention** | Decoder 自身 | **Encoder 输出** | Decoder 向 Encoder "提问" |
| FFN | 自身 | 自身 | 非线性变换 |

Cross-Attention 公式：

$$
\text{CrossAttn} = \text{softmax}\left(\frac{Q_{dec} K_{enc}^T}{\sqrt{d_k}}\right) V_{enc}
$$

> [!example] Cross-Attention 的含义
> 翻译任务中，Decoder 在生成英文时，需要回头看中文原文的哪些词最相关。Q = "我现在要翻译到哪了？"，K = 中文原文的关键信息索引，V = 中文原文的内容。

### 原始位置编码：Sinusoidal

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

与 RoPE 的区别：Sinusoidal 把位置编码**加到 Embedding 上**，RoPE 把旋转**施加到 Q 和 K 上**。

> [!note] 为什么现在不用 Encoder-Decoder？
> 1. **Decoder-Only 更简洁**：不需要 Encoder 和 Cross-Attention，参数效率更高
> 2. **Scaling Law 验证**：研究表明 Decoder-Only 架构在规模扩大时效果更好
> 3. **统一生成范式**：所有任务（翻译、摘要、问答）都可以统一为"续写"任务
>
> 详见 [[BERT vs GPT]]。

---

## 常见陷阱与解决方案

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| 忘记位置编码 | 模型不理解词序 | Attention 无序 | 加入 RoPE 或 Sinusoidal |
| 没加 Causal Mask | 生成时偷看未来 | 没遮住未来位置 | 上三角设为 $-\infty$ |
| 没除 $\sqrt{d_k}$ | Softmax 饱和、不收敛 | 分数过大 | 缩放分数 |
| 用 BatchNorm 代替 RMSNorm | 变长序列出错 | 依赖 batch 统计 | 用 RMSNorm 或 LayerNorm |
| 残差维度不匹配 | 报错 | 子层改了维度 | 保持输入输出维度一致 |
| RoPE 只旋转了 V | 位置信息无效 | RoPE 应作用于 Q 和 K | 只旋转 Q 和 K，不旋转 V |
| 忘记输出投影 $W_O$ | 多头结果混乱 | 各头输出没融合 | Concat 后必须过 $W_O$ |
| 用 Post-Norm | 深层网络训练不稳定 | 梯度路径被阻 | 改用 Pre-Norm |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| Self-Attention | 每个词同时看向所有词，计算关联度后加权求和 |
| Q/K/V | Query=我想问什么, Key=我能答什么, Value=我的内容 |
| 多头注意力 | 多个 Attention 并行，各自关注不同关系 |
| 输出投影 $W_O$ | 把多个头的结果融合成一个统一表示 |
| RoPE | 对 Q/K 做旋转变换，让 Attention 自然包含相对位置 |
| Causal Mask | 遮住"未来"信息，防止偷看 |
| Padding Mask | 遮住填充位置，忽略无效 Token |
| Pre-RMSNorm | 在子层之前归一化，去掉均值的 LayerNorm |
| SwiGLU | 门控 FFN：一路门控（Swish）× 一路内容 |
| 残差连接 | 让梯度跳过子层直接传播 |
| Teacher Forcing | 训练时用真实答案作为 Decoder 输入 |
| 权重共享 | LM Head 和 Token Embedding 共享权重 |
| Cross-Attention | Decoder 的 Q 看 Encoder 的 K/V（原始架构） |

---

## 下一步学习

- [[MLP-DNN完整流程详解]] — DNN 基础：线性层、激活函数、反向传播
- [[CNN完整流程详解]] — CNN：卷积、池化、空间特征提取
- [[ViT完整流程详解]] — 把 Transformer 用在图像上：Patch → Token → Transformer
- [[Self-Attention数学推导]] — 深入 Q/K/V 的数学本质
- [[位置编码详解]] — Sinusoidal vs Learned vs RoPE vs ALiBi
- [[BERT vs GPT]] — Encoder-Only vs Decoder-Only 架构对比
- [[优化器对比]] — SGD、Momentum、AdamW 的原理与选择
- [[反向传播详解]] — 链式法则与自动求导
- [[激活函数对比]] — ReLU、GELU、Swish、SwiGLU 对比
- [[BatchNorm详解]] — BatchNorm vs LayerNorm vs RMSNorm
- [[大模型完整生命周期-从训练到使用]] — 从预训练到推理的完整流程
- [[Encoder-Decoder Transformer完整流程详解]] — 原始 Encoder-Decoder 架构：双向注意力、Cross-Attention、Teacher Forcing 与自回归解码
