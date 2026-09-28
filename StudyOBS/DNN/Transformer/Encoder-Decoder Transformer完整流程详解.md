---
tags:
  - 深度学习
  - Transformer
  - Encoder-Decoder
  - 注意力机制
  - NLP
  - 机器翻译
  - PyTorch
created: 2026-08-24
aliases:
  - Encoder-Decoder Transformer
  - 原始Transformer
  - Seq2Seq Transformer
  - Cross-Attention
  - 交叉注意力
---

# Encoder-Decoder Transformer 完整流程详解

> [!abstract] 概述
> 本文对照 [[Transformer完整流程详解]]（Decoder-Only 主流架构），完整拆解 **2017 年原始论文《Attention Is All You Need》的 Encoder-Decoder 架构**——它是 Transformer 家族的起点，也是 T5、Whisper、机器翻译等模型沿用至今的标准架构。
>
> 以中译英任务为例：源句 **"我爱深度学习"** → 目标句 **"I love deep learning"**，用实际维度（$d_{model}=512$、8 头、Encoder 6 层 + Decoder 6 层）逐步走完从输入到输出、从训练到推理的全过程。
>
> 与 Decoder-Only 相比的三大核心差异：
> 1. **Encoder 双向注意力**——源句所有词互相可见，没有 Causal Mask
> 2. **Cross-Attention（交叉注意力）**——Decoder 每一层都向 Encoder"提问查资料"
> 3. **Post-LayerNorm + Sinusoidal 位置编码**——原始设计（主流大模型已换成 Pre-RMSNorm + RoPE）
>
> **一句话总结**：Encoder 像把整本中文书读透、做好笔记的读书人（前后随便翻看）；Decoder 像拿着笔记逐句口译的翻译官——每写一个英文词都要回头查一遍笔记，而且只能顺着已说出的话往下说，不能抢答未来。

---

## 架构家族：三种 Transformer

| 架构 | 代表模型 | 注意力形式 | 擅长任务 |
|------|---------|-----------|---------|
| **Encoder-Only** | BERT | 双向 Self-Attention（无 Mask） | 理解类：分类、抽取、embedding |
| **Decoder-Only** | GPT / LLaMA | 单向 Masked Self-Attention | 生成类：续写、对话、通用大模型 |
| **Encoder-Decoder** | 原始 Transformer / T5 / Whisper | 双向（编码）+ 单向（解码）+ Cross | 序列到序列转换：翻译、语音识别、摘要 |

详见 [[BERT vs GPT]]。本文的主角是第三种——**输入一种序列，输出另一种序列**，输入输出可以长度不同、语言不同、甚至模态不同（语音→文本）。

---

## 流程总览

```mermaid
flowchart TD
    SRC["源句(中文): 我 爱 深 度 学 习<br/>Token IDs [6]"] --> SEMB["源 Embedding + Sinusoidal PE<br/>[6, 512]"]

    SEMB --> ENC1
    subgraph ENC["Encoder × 6 层"]
        ENC1["双向 Self-Attention<br/>(无 Causal Mask, 只有 Padding Mask)"] --> ENC2["Add & LayerNorm"]
        ENC2 --> ENC3["FFN (ReLU)<br/>512 → 2048 → 512"]
        ENC3 --> ENC4["Add & LayerNorm"]
    end
    ENC --> MEM["Encoder 输出 = Memory<br/>[6, 512]  ← '源句的完整笔记'"]

    MEM --> CROSS

    TGT["目标句(英文, 训练时右移一位):<br/>&lt;BOS&gt; I love deep learning [5]"] --> TEMB["目标 Embedding + Sinusoidal PE<br/>[5, 512]"]
    TEMB --> DEC1
    subgraph DEC["Decoder × 6 层"]
        DEC1["Masked Self-Attention<br/>(Causal Mask)"] --> DEC2["Add & LayerNorm"]
        DEC2 --> CROSS["Cross-Attention<br/>Q=Decoder [5,512]<br/>K/V=Memory [6,512]"]
        CROSS --> DEC3["Add & LayerNorm"]
        DEC3 --> DEC4["FFN (ReLU)"]
        DEC4 --> DEC5["Add & LayerNorm"]
    end
    DEC --> LIN["Linear 512 → 37000<br/>(与 Embedding 共享权重)"]
    LIN --> SOFT["Softmax → 概率"]
    SOFT --> LOSS["CrossEntropyLoss<br/>预测下一个目标词"]
    LOSS --> BACK["反向传播 → 更新所有参数"]

    style SRC fill:#e1f5fe
    style TGT fill:#e1f5fe
    style ENC fill:#f3e5f5
    style DEC fill:#e8f5e9
    style CROSS fill:#fff3e0
    style MEM fill:#fff3e0
    style LOSS fill:#fce4ec
    style BACK fill:#c8e6c9
```

> [!note] 与 Decoder-Only 流程图对照
> 把本文流程图里的 Encoder 和 Cross-Attention 删掉，剩下的就是 [[Transformer完整流程详解]] 的主干。Decoder 的 Masked Self-Attention、FFN、残差连接两者完全一致——区别只在"多了一个可以随时查阅的外部记忆"。

---

## 实际维度参数

沿用原始论文的 base 模型配置：

| 配置项 | 值 | 说明 |
|--------|-----|------|
| $L_{src}$ | 6 | 源句长度（"我 爱 深 度 学 习"） |
| $L_{tgt}$ | 5 | 目标句长度（`<BOS>` + "I love deep learning"） |
| $d_{model}$ | 512 | 模型隐藏维度 |
| $h$（num_heads） | 8 | 注意力头数 |
| $d_k = d_v$ | 64 | 每个头的维度 |
| $d_{ff}$ | 2048 | FFN 中间层维度 |
| $N$ | 6 + 6 | Encoder 6 层 + Decoder 6 层 |
| $V$（vocab_size） | 37000 | BPE 词表（源语言/目标语言共享） |

> [!important] 两个序列长度互相独立
> $L_{src}=6$ 和 $L_{tgt}=5$ 可以完全不同——中文 6 个词翻译成英文 4 个词（加 `<BOS>` 共 5 个位置）。这是 Encoder-Decoder 架构"序列到序列"的本质：输入输出长度解耦。而 Decoder-Only 的输入输出在同一个序列里。

---

## 第 0 步：数据预处理

### 0.1 BPE 分词（源句和目标句各分一遍）

```
源句:   "我爱深度学习" → [12, 87, 203, 45, 89, 156]          # 6 个 token
目标句: "I love deep learning" → [77, 101, 342, 877]          # 4 个 token
```

原始论文在 WMT 英德/英法语料上训练 BPE，得到约 37000 个共享词表条目——**源语言和目标语言用同一个词表**（中英混合词表也常见），这样 Embedding 矩阵只需一份。

### 0.2 Token Embedding

$$
X_{src} = \text{Embedding}(\text{src\_ids}) \in \mathbb{R}^{6 \times 512}, \quad X_{tgt} = \text{Embedding}(\text{tgt\_ids}) \in \mathbb{R}^{5 \times 512}
$$

| 变量 | 形状 | 说明 |
|------|------|------|
| Embedding 矩阵 | $[37000, 512]$ | 可学习参数，源/目标共享一份 |
| $X_{src}$ | $[6, 512]$ | 源句 6 个词的向量 |
| $X_{tgt}$ | $[5, 512]$ | 目标句 5 个位置的向量 |

### 0.3 Sinusoidal 位置编码（加法注入）

> [!important] 与主流架构的关键差异
> 主流大模型用 RoPE 在 Attention 内部旋转 Q/K（见 [[Transformer完整流程详解]] 第 1.4 节）；原始 Transformer 则在**进入网络之前**就把位置编码**加**到 Embedding 上：

$$
X = \text{Embedding}(\text{ids}) \times \sqrt{d_{model}} + PE
$$

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

| 维度对 | 频率 | 波浪节奏 | 擅长区分 |
|--------|------|---------|---------|
| 第 0 对 | $1$ | 最快，每个位置变一圈 | 相邻词 |
| 第 1 对 | $\approx 0.74$ | 较快 | 短距离 |
| …… | …… | …… | …… |
| 第 255 对 | $\approx 0.0001$ | 最慢，几千个位置才变一圈 | 远距离 |

> [!example] 类比：多把不同精度的尺子
> 512 维两两配对成 256 对"波浪"，每对一个频率。高频波浪起伏快，量得出"爱"和"深"差几个词；低频波浪起伏慢，量得出第 1 个词和第 5000 个词差多远。多频率叠加 = 细刻度和粗刻度的尺子同时用。这个思想和 RoPE 的多频率设计同源，详见 [[位置编码详解]]。

**为什么乘 $\sqrt{d_{model}}$？** Embedding 初始方差较小，乘 22.6 倍放大后，位置编码的量级才不会把词义信息"淹没"——工程细节，但原始论文明确这么做。

**为什么用固定公式而不学习？** 作者发现两者效果几乎一样，而固定编码可以外推到训练时没见过的更长序列。

```python
class SinusoidalPE(nn.Module):
    def __init__(self, d_model=512, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()          # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000) / d_model))            # [256]
        pe[:, 0::2] = torch.sin(position * div_term)                    # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)                    # 奇数维
        self.register_buffer('pe', pe)                                  # 固定值，不学习

    def forward(self, x):            # x: [batch, seq_len, d_model]
        return x + self.pe[:x.size(1)].unsqueeze(0)                     # 加法注入
```

> [!note] 两套序列都要加位置编码
> Encoder 的输入和 Decoder 的输入**各自**加 Sinusoidal PE——Encoder 用源句位置（0~5），Decoder 用目标句位置（0~4）。忘了给 Decoder 加，生成的词序会混乱。

---

## Encoder：读懂源句

Encoder 的任务是**理解**，输出一份"源句笔记"（Memory）。每个 Encoder Block 含 2 个子层：双向 Self-Attention + FFN，全部 Post-LayerNorm。

### 1.1 双向 Self-Attention（无 Causal Mask）

计算流程与 [[Transformer完整流程详解]] 第 1 层完全一致（Q/K/V 投影 → 拆 8 头 → 缩放点积 → 拼接 → $W_O$ 输出投影），数学本质见 [[Self-Attention数学推导]]。唯一的区别在 **Mask**：

| | Decoder-Only（主流） | Encoder（原始论文） |
|---|---|---|
| Causal Mask（遮未来） | **有** | **没有** |
| Padding Mask（遮填充） | 有 | 有 |

> [!important] 为什么 Encoder 可以"看未来"？
> 因为源句是**一次性完整给定**的，不存在"偷看答案"的问题——翻译时中文原文就在眼前，"习"看"我"（后看前）和"我"看"习"（前看后）同样合法。而 Decoder 生成目标句时，未来的词**还不存在**，必须遮住。
>
> 类比：读书人拿到的是完整的书，前后随便翻；翻译官是现场口译，观众在听他说第 3 句时，他不能把第 4 句提前说出来。

**双向注意力矩阵**（$6 \times 6$，主对角线对称区域全部可见）：

| | 我 | 爱 | 深 | 度 | 学 | 习 |
|---|---|---|---|---|---|---|
| **我** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **爱** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| **深** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| …… | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

对比 Decoder-Only 的下三角矩阵——Encoder 是**满矩阵**（仅源句 PAD 位置除外）。

### 1.2 Post-LayerNorm 与残差连接

原始论文采用 **Post-Norm**：先残差相加，再归一化。

$$
x_{out} = \text{LayerNorm}(x + \text{Sublayer}(x))
$$

LayerNorm 对每个 token 的 512 维向量独立归一化（减均值、除标准差、再缩放平移），与 BatchNorm 的区别详见 [[BatchNorm详解]]：

$$
\text{LN}(x) = \gamma \cdot \frac{x - \mu}{\sigma} + \beta
$$

| 对比 | Post-Norm（原始论文） | Pre-Norm（主流大模型） |
|------|----------------------|----------------------|
| 公式 | $x = \text{LN}(x + \text{Sublayer}(x))$ | $x = x + \text{Sublayer}(\text{LN}(x))$ |
| 残差路径 | 每次经过 LN，梯度被缩放 | 恒等通路，梯度直通 |
| 深层可训性 | 12 层以上难训 | 百层也能训 |
| 为何能用 | 原始只有 6 层 + 学习率 warmup | GPT-2 之后标配 |

> [!note] 和 ResNet v1/v2 的呼应
> "归一化放在残差相加之前还是之后"与 [[ResNet详解]] 中"激活放在相加之前还是之后"（v1 先加后激活 / v2 先激活后加）是同一类争论：都是为了让梯度有一条不被打扰的恒等高速路。原始 Transformer 选了 v1 式的 Post-Norm，主流大模型选了 v2 式的 Pre-Norm。

### 1.3 FFN（ReLU 版）

$$
\text{FFN}(x) = \max(0,\ x W_1 + b_1)\, W_2 + b_2
$$

| 参数 | 形状 | 说明 |
|------|------|------|
| $W_1$ | $[512, 2048]$ | 升维 4 倍 |
| $W_2$ | $[2048, 512]$ | 降回原维度 |

原始论文用 ReLU；主流大模型换成 SwiGLU（见 [[Transformer完整流程详解]] 第 2 层、[[激活函数对比]]），机制不变：**先升维、非线性、再降维**，给每个位置独立"加工"信息。

### 1.4 Encoder Block 堆叠 → Memory

6 层串联，每层输入输出都是 $[6, 512]$：

```mermaid
graph LR
    EIN["Embedding+PE<br/>[6,512]"] --> E1["Encoder Block 1"]
    E1 --> E2["Block 2"] --> E3["..."] --> E6["Block 6"]
    E6 --> MEM["Memory<br/>[6,512]"]

    style EIN fill:#e1f5fe
    style E1 fill:#f3e5f5
    style MEM fill:#fff3e0
```

最后一层的输出称为 **Memory**（也有人称 encoder output / cross-attention 的 K/V 来源）。它不是"一个句子的摘要"，而是**6 个位置各 512 维的完整表示**——每个源词都被双向上下文充分加工过（"度"的表示里已经混入了"深度"这个组合的语义）。

> [!example] 类比
> Memory 就像读书人交出的**逐段笔记**：不是一句话总结，而是每一段都有批注的精读笔记。后面翻译官（Decoder）写每个英文词时，都能翻到对应段落。

---

## Decoder：逐词生成目标句

每个 Decoder Block 含 **3 个子层**（比主流 Decoder-Only 多一个 Cross-Attention）：

```mermaid
graph TD
    DIN["Decoder 输入<br/>已生成的目标词 [L_tgt, 512]"] --> MSA
    MSA["① Masked Self-Attention<br/>Q/K/V 都来自 Decoder"] --> R1["Add & LN"]
    R1 --> CA["② Cross-Attention<br/>Q 来自 Decoder<br/>K/V 来自 Encoder Memory"]
    CA --> R2["Add & LN"]
    R2 --> FFN["③ FFN (ReLU)"] --> R3["Add & LN"]
    R3 --> OUT["输出 [L_tgt, 512]"]

    style MSA fill:#f3e5f5
    style CA fill:#fff3e0
    style FFN fill:#e8f5e9
```

### 2.1 Masked Self-Attention（与 Decoder-Only 完全一致）

Causal Mask + Padding Mask，遮住未来、遮住填充，逐词自回归的保证。公式、mask 矩阵、缩放细节全部同 [[Transformer完整流程详解]] 第 1.5–1.6 节，此处不重复。

作用：**已生成内容之间互相关注**。生成"learning"时，先看自己已经写下的"I love deep"，保持语法连贯。

### 2.2 Cross-Attention：本文的核心新增

> [!important] Q/K/V 的来源不同了
> Self-Attention 的 Q/K/V 来自同一个序列；**Cross-Attention 的 Q 来自 Decoder，K/V 来自 Encoder Memory**：

$$
\text{CrossAttn}(x_{dec}, M) = \text{softmax}\left(\frac{Q_{dec} K_{enc}^T}{\sqrt{d_k}}\right) V_{enc}
$$

| 步骤 | 公式 | 形状 | 说明 |
|------|------|------|------|
| Q 投影 | $Q = x_{dec} W_Q^{cross}$ | $[5, 512]$ → 拆头 $[8, 5, 64]$ | Decoder 的"提问" |
| K 投影 | $K = M W_K^{cross}$ | $[6, 512]$ → 拆头 $[8, 6, 64]$ | 原文的"索引" |
| V 投影 | $V = M W_V^{cross}$ | $[6, 512]$ → 拆头 $[8, 6, 64]$ | 原文的"内容" |
| 打分 | $Q K^T / \sqrt{64}$ | $[8, 5, 6]$ | **长方形矩阵！** |
| Softmax | 按行归一化 | $[8, 5, 6]$ | 每个目标词对 6 个源词的权重和为 1 |
| 加权求和 | $A V$ | $[8, 5, 64]$ → 拼接 $[5, 512]$ | 按权重取出源句信息 |
| 输出投影 | $W_O^{cross}$ | $[5, 512]$ | 融合 8 个头 |

> [!note] 注意力矩阵是长方形
> Self-Attention 的注意力矩阵是方阵（$L \times L$）；Cross-Attention 的是**长方形**（$L_{tgt} \times L_{src} = 5 \times 6$）——行是目标词，列是源词。这张表就是机器翻译里的**软对齐（soft alignment）**：

| | 我 | 爱 | 深 | 度 | 学 | 习 |
|---|---|---|---|---|---|---|
| **I** | **0.75** | 0.05 | 0.04 | 0.04 | 0.06 | 0.06 |
| **love** | 0.05 | **0.85** | 0.02 | 0.02 | 0.03 | 0.03 |
| **deep** | 0.03 | 0.03 | **0.55** | **0.30** | 0.05 | 0.04 |
| **learning** | 0.03 | 0.03 | 0.10 | 0.12 | **0.60** | **0.12** |

"I"对齐"我"，"love"对齐"爱"——模型自己学会的，没人标注过对齐关系。注意 **"deep"同时高权重对齐"深"和"度"**：一个英文词对多个中文词，这正是注意力"软"对齐的优势。

> [!example] 类比：翻译官查笔记
> 翻译官（Decoder）每写一个英文词，都要回头查一遍中文笔记（Memory）：
> - Q 是翻译官当前的疑问："我正在译'深度'这个概念，笔记里哪里相关？"
> - K 是笔记每段的标签，V 是笔记每段的内容
> - 疑问和标签越匹配，权重越高，就把那一段的内容抄过来用
>
> **每一层 Decoder Block 都有自己的 Cross-Attention**——浅层查词汇对齐，深层查句式结构，6 层各自"查笔记"6 次，越查越聚焦。

> [!warning] Cross-Attention 的 Mask 规则
> - **不需要 Causal Mask**：源句全部可见，"看未来"的概念只对生成中的目标句有意义
> - **需要源句 Padding Mask**：源句里的 `<PAD>` 位置没有意义，注意力权重必须置 0
> - 每个 Decoder 层的 Cross-Attention **独立拥有自己的** $W_Q^{cross}, W_K^{cross}, W_V^{cross}, W_O^{cross}$，不与 Self-Attention 共享

### 2.3 FFN 与堆叠

FFN 与 Encoder 的完全相同（ReLU，512→2048→512），残差 + Post-LN 结构也相同。6 层 Decoder Block 串联，形状始终是 $[5, 512]$。

---

## 输出层

$$
\text{logits} = x_{final} \cdot W_{out}^T \in \mathbb{R}^{5 \times 37000}
$$

| 特性 | 原始 Transformer | 主流 Decoder-Only |
|------|----------------|------------------|
| Final Norm | **没有**（直接接 Linear） | Final RMSNorm |
| 权重共享 | $W_{out}$ = Embedding 矩阵，且**源/目标/输出三者共享** | Embedding = LM Head |
| 输出 | $[5, 37000]$ | $[L, 50000]$ |

> [!note] 原始论文没有 Final Norm
> Post-Norm 架构每层输出都已经过 LayerNorm，最后一层天然是归一化的，所以不需要额外的 Final Norm。Pre-Norm 架构的残差主干未经归一化，才需要在输出前补一个 Final Norm——细节差异背后是架构逻辑的自洽。

---

## 训练：Teacher Forcing

### 目标句右移一位

| Decoder 输入（右移 + `<BOS>`） | 预测目标 |
|------|------|
| `<BOS>` | I |
| `<BOS>` I | love |
| `<BOS>` I love | deep |
| `<BOS>` I love deep | learning |
| `<BOS>` I love deep learning | `<EOS>` |

> [!important] Teacher Forcing 是什么
> 训练时**不用模型自己生成的词**，而是把**真实的正确答案**（右移一位后）喂给 Decoder。这和 [[Transformer完整流程详解]] 里 Decoder-Only 的训练方式相同——整个目标句一次并行输入，Causal Mask 保证位置 $t$ 只看 $\leq t$，每个位置同时预测下一个词。
>
> 类比：学生做练习题时，每写一步都允许翻看标准答案的**前一步**，只需保证"下一步"写对——比自己蒙着写一遍再对答案，学习信号密集得多。

### 损失与训练细节

$$
L = -\frac{1}{L_{tgt}} \sum_{t=1}^{L_{tgt}} \log P(\text{word}_{t+1} \mid \text{src}, \ \text{tgt}_{\leq t})
$$

原始论文的训练配方（都是当时的工程智慧）：

| 组件 | 设置 | 说明 |
|------|------|------|
| 损失 | CrossEntropy + **Label Smoothing 0.1** | 把 one-hot 标签软化成 0.9/0.1 分布，防止过度自信；困惑度变差但翻译 BLEU 提升 |
| 优化器 | Adam（$\beta_1=0.9$, $\beta_2=0.98$） | 见 [[优化器对比]] |
| 学习率 | **Noam 调度**：先 warmup 4000 步线性升，再按步数平方根衰减 | Post-Norm 训练不稳，warmup 是救命稻草 |
| Dropout | 0.1（残差 + Embedding+PE 之和上） | 见 [[过拟合与正则化]] |

```python
# 训练循环骨架
logits = model(src_ids, tgt_in_ids)         # tgt_in = [<BOS>, I, love, deep, learning]
loss = criterion(logits.reshape(-1, vocab), # [5*L, 37000]
                 tgt_out.reshape(-1))       # tgt_out = [I, love, deep, learning, <EOS>]
loss.backward()
optimizer.step()
```

### 反向传播链路

```mermaid
graph TD
    LOSS["Loss"] --> LIN["W_out 反向"]
    LIN --> DEC6["Decoder Block 6 反向"]
    DEC6 -->|"Cross-Attn 梯度<br/>沿 K/V 流向 Memory"| ENC6["Encoder Block 6 反向"]
    DEC6 -->|"Masked Self-Attn 梯度"| DEC5["Decoder Block 5 ..."]
    DEC5 --> DEC1["... Block 1 → 目标 Embedding"]
    ENC6 --> ENC1["Encoder Block 1 ... → 源 Embedding"]

    style LOSS fill:#fce4ec
    style DEC6 fill:#e8f5e9
    style ENC6 fill:#f3e5f5
```

> [!note] 梯度穿过 Cross-Attention 双向流动
> Decoder 的损失梯度有两条回传路径：① 经 Masked Self-Attention 在 Decoder 内部逐层下传；② 经 Cross-Attention 的 $K/V$ **流回 Encoder**，一路更新到源句 Embedding。端到端联合训练，Encoder 被"翻译官的实际需求"反向塑造——这也是 [[反向传播详解]] 链式法则跨子图的典型场景。

---

## 推理：自回归解码 + KV Cache + Beam Search

### 自回归逐词生成

训练时并行、推理时逐词——每生成一个词，把它拼回输入再预测下一个：

```mermaid
graph LR
    S1["输入: &lt;BOS&gt;<br/>→ 生成 I"] --> S2["输入: &lt;BOS&gt; I<br/>→ 生成 love"]
    S2 --> S3["输入: &lt;BOS&gt; I love<br/>→ 生成 deep"]
    S3 --> S4["→ learning"] --> S5["→ &lt;EOS&gt; 停止"]
```

### KV Cache：推理加速的关键

| 缓存对象 | 计算次数 | 原因 |
|---------|---------|------|
| **Encoder Memory** | **整个生成过程只算 1 次** | 源句不变，6 层 Encoder 前向一次后存起来 |
| Decoder Self-Attn 的 K/V | 每步追加 1 行缓存 | 已生成的词不变，旧的 K/V 不用重算 |
| Cross-Attn 的 K/V | 从 Memory 投影一次后固定复用 | $K/V$ 只依赖 Memory，与生成进度无关 |

> [!example] 类比
> 翻译官开工前把中文笔记通读一遍（Encoder 只跑一次），之后全程摊在桌上随时查；自己已经说出口的话记在便签上（Self-Attn 缓存），每说一个新词只需新写一张便签，而不是把前面的话重新说一遍。

没有 KV Cache 时生成长度为 $n$ 的句子要 $O(n^2)$ 次 Decoder 前向，缓存后降为 $O(n)$ 次——和 Decoder-Only 的 KV Cache 是同一个技术，见 [[大模型完整生命周期-从训练到使用]]。

### Greedy vs Beam Search

| 策略 | 做法 | 风险/收益 |
|------|------|----------|
| Greedy | 每步取概率最大的词 | 快，但一步错步步错 |
| **Beam Search**（原始论文用） | 每步保留概率最高的 4 条候选句，最终选总分最高的 | 翻译质量更高；配长度惩罚 $\text{score}/L^{\alpha}$（$\alpha=0.6$）防止偏爱短句 |

> [!note] 为什么对话大模型不用 Beam Search？
> 翻译只有一个"正确"答案，收敛路径合适；开放对话里 Beam Search 容易生成千篇一律的"安全句"。这也是任务属性决定解码策略的例子。

---

## 所有可学习参数汇总

### 单层参数对比

| 组件 | Encoder 层 | Decoder 层 |
|------|-----------|-----------|
| Self-Attention（$W_Q, W_K, W_V, W_O$） | 4×262,144 = 1,048,576 | 1,048,576 |
| Cross-Attention（$W_Q, W_K, W_V, W_O$） | — | 1,048,576 |
| FFN（$W_1 + W_2$） | 2,097,152 | 2,097,152 |
| LayerNorm（$\gamma, \beta$ 各 512） | 2 × 1,024 = 2,048 | 3 × 1,024 = 3,072 |
| **单层合计** | **≈ 3,147,776** | **≈ 4,197,376** |

### 全模型参数

| 组件 | 参数量 |
|------|--------|
| Embedding（源/目标/输出共享） | $37000 \times 512 = 18,944,000$ |
| Encoder 6 层 | $6 \times 3,147,776 = 18,886,656$ |
| Decoder 6 层 | $6 \times 4,197,376 = 25,184,256$ |
| **总计** | **≈ 63,014,912（约 6300 万）** |

原始论文报告 base 模型 65M 参数——差值来自各层偏置和分类头细节，量级一致。

> [!tip] Decoder 层比 Encoder 层贵 33%
> 多出的 Cross-Attention 让每个 Decoder 层有 3 个子层。同样的层数预算下，Encoder-Decoder 的 Decoder 侧参数更多——这也是大模型转向 Decoder-Only 的成本考量之一。

---

## 完整 PyTorch 代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SinusoidalPE(nn.Module):
    def __init__(self, d_model=512, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):                       # x: [B, L, d]
        return x + self.pe[:x.size(1)].unsqueeze(0)

class MultiHeadAttention(nn.Module):
    """Self-Attention: q_input == kv_input; Cross-Attention: 两者不同"""
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        self.num_heads, self.d_k = num_heads, d_model // num_heads
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def _split(self, x):                        # [B, L, 512] → [B, h, L, 64]
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, q_input, kv_input, mask=None):
        Q, K, V = self._split(self.W_Q(q_input)), \
                  self._split(self.W_K(kv_input)), \
                  self._split(self.W_V(kv_input))
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)  # [B,h,L_q,L_kv]
        if mask is not None:
            scores = scores + mask
        attn = F.softmax(scores, dim=-1)
        out = attn @ V                                          # [B,h,L_q,64]
        B, _, L_q, _ = out.shape
        out = out.transpose(1, 2).reshape(B, L_q, -1)           # 拼接 [B,L_q,512]
        return self.W_O(out)

class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Linear(d_ff, d_model))
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_pad_mask):         # Post-LN: 先加再归一化
        x = self.ln1(x + self.drop(self.attn(x, x, src_pad_mask)))
        x = self.ln2(x + self.drop(self.ffn(x)))
        return x                                 # [B, L_src, 512]

class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model)
        self.cross_attn = MultiHeadAttention(d_model)            # 独立的一套 Q/K/V/O
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                 nn.Linear(d_ff, d_model))
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_pad_mask):
        # ① Masked Self-Attention（Q/K/V 都来自 Decoder）
        x = self.ln1(x + self.drop(self.self_attn(x, x, tgt_mask)))
        # ② Cross-Attention（Q 来自 Decoder，K/V 来自 Memory）
        x = self.ln2(x + self.drop(self.cross_attn(x, memory, src_pad_mask)))
        # ③ FFN
        x = self.ln3(x + self.drop(self.ffn(x)))
        return x                                 # [B, L_tgt, 512]

class EncoderDecoderTransformer(nn.Module):
    def __init__(self, vocab=37000, d_model=512, n_layers=6):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pe = SinusoidalPE(d_model)
        self.enc_layers = nn.ModuleList([EncoderLayer() for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer() for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab)
        self.lm_head.weight = self.embed.weight   # 三处共享权重
        self.d_model = d_model

    def encode(self, src_ids, src_pad_mask):
        x = self.pe(self.embed(src_ids) * math.sqrt(self.d_model))
        for layer in self.enc_layers:
            x = layer(x, src_pad_mask)
        return x                                  # Memory [B, L_src, 512]

    def decode(self, tgt_in_ids, memory, tgt_mask, src_pad_mask):
        x = self.pe(self.embed(tgt_in_ids) * math.sqrt(self.d_model))
        for layer in self.dec_layers:
            x = layer(x, memory, tgt_mask, src_pad_mask)
        return self.lm_head(x)                    # [B, L_tgt, vocab]

    def forward(self, src_ids, tgt_in_ids, src_pad_mask, tgt_mask):
        memory = self.encode(src_ids, src_pad_mask)   # Encoder 只需一次
        return self.decode(tgt_in_ids, memory, tgt_mask, src_pad_mask)

# === 使用示例 ===
model = EncoderDecoderTransformer()
src = torch.tensor([[12, 87, 203, 45, 89, 156]])      # 我爱深度学习
tgt_in = torch.tensor([[1, 77, 101, 342, 877]])        # <BOS> I love deep learning
tgt_out = torch.tensor([[77, 101, 342, 877, 2]])       # I love deep learning <EOS>

L_t = tgt_in.size(1)
causal = torch.triu(torch.full((L_t, L_t), float('-inf')), diagonal=1)
logits = model(src, tgt_in, None, causal)             # [1, 5, 37000]
loss = F.cross_entropy(logits.reshape(-1, 37000), tgt_out.reshape(-1))
print(f"logits 形状: {logits.shape}, loss: {loss.item():.4f}")
```

---

## 维度变化速查表

以 $L_{src}=6$, $L_{tgt}=5$, $d_{model}=512$, $h=8$ 为例（去掉 batch）：

| 步骤 | 操作 | 形状 |
|------|------|------|
| **Encoder 侧** | | |
| 源 Token IDs | 分词 | $[6]$ |
| Embedding + PE | 查表 + 加法 | $[6, 512]$ |
| Self-Attn Q/K/V | 投影拆头 | $[8, 6, 64]$ |
| 双向注意力分数 | $QK^T$（无 Causal Mask） | $[8, 6, 6]$ |
| Encoder Block ×6 | 输入输出同形 | $[6, 512]$ |
| **Memory** | Encoder 输出 | $[6, 512]$ |
| **Decoder 侧** | | |
| 目标 Token IDs（右移+BOS） | 分词 | $[5]$ |
| Embedding + PE | 查表 + 加法 | $[5, 512]$ |
| Masked Self-Attn 分数 | Causal Mask | $[8, 5, 5]$ |
| Cross-Attn Q | 来自 Decoder | $[8, 5, 64]$ |
| Cross-Attn K/V | 来自 Memory | $[8, 6, 64]$ |
| **Cross-Attn 分数** | $Q_{dec}K_{enc}^T$ | $[8, 5, 6]$ ← 长方形 |
| Cross-Attn 输出 | 加权求和 + $W_O$ | $[5, 512]$ |
| Decoder Block ×6 | 输入输出同形 | $[5, 512]$ |
| **输出层** | | |
| Linear（共享权重） | 映射到词表 | $[5, 37000]$ |
| Softmax | 概率分布 | $[5, 37000]$ |

---

## Encoder-Decoder vs Decoder-Only 全面对比

| 维度 | 原始 Encoder-Decoder | 主流 Decoder-Only |
|------|---------------------|-------------------|
| 输入输出 | 两个独立序列（长度可不同） | 一个序列（自己续写自己） |
| 注意力种类 | 双向 + 单向 + Cross，共 3 种 | 单向 1 种 |
| 源句信息注入 | Cross-Attention 显式查询 | 拼进上下文，靠 Self-Attention 消化 |
| 归一化 | Post-LayerNorm | Pre-RMSNorm |
| 位置编码 | Sinusoidal（加法） | RoPE（旋转） |
| FFN | ReLU | SwiGLU |
| Final Norm | 无 | RMSNorm |
| Encoder 计算次数（推理） | 1 次（Memory 缓存） | 无 Encoder |
| 典型任务 | 翻译、语音识别、摘要 | 对话、续写、通用任务 |
| 代表模型 | T5, BART, Whisper, mBART | GPT, LLaMA, Qwen |

> [!note] Decoder-Only 如何"干掉"Encoder-Decoder？
> 把源句直接拼在目标句前面（"请翻译：我爱深度学习 →"），一个 Decoder 也能做翻译——Prompt 工程统一了所有任务。加上 Scaling Law 验证的规模优势和训练简洁性，大模型全面转向 Decoder-Only。但**固定输入 + 变长输出**的任务（语音识别、翻译生产系统）里，Encoder-Decoder 依然是效率与质量的最优解之一，详见 [[Transformer完整流程详解]] 扩展节与 [[BERT vs GPT]]。

---

## 现代应用与机器人方向

- **机器翻译**：Google 翻译曾把生产系统换成此架构，BLEU 显著提升；如今多数翻译服务仍是 Encoder-Decoder 变体。
- **T5 / BART / mT5**：把翻译架构泛化成"文本到文本"统一框架——一切 NLP 任务都转成序列到序列。
- **Whisper（语音识别）**：音频特征过 Encoder（理解语音），Decoder 逐词生成文本——机器人**语音指令**的标配方案，端侧可在 RDK X5 这类开发板部署小尺寸版本。
- **图像描述 / 视觉问答**：[[ViT完整流程详解]] 或 CNN 提取图像特征作"源序列"，Decoder 生成文字描述。
- **VLA（视觉-语言-动作）模型**：把相机图像特征作为 K/V、以 Cross-Attention 注入策略网络，本质就是本文的 Cross-Attention 思想在机器人控制上的复用——"每决定一个动作，都回头看一眼相机画面"，呼应 [[强化学习在机器人中的应用]]。

---

## 常见陷阱

| 陷阱 | 症状 | 原因 | 解决方案 |
|------|------|------|----------|
| Cross-Attn 的 K/V 接成了 Decoder 自身 | 翻译质量崩坏 | 退化成 Decoder-Only，看不到源句 | K/V 必须来自 Encoder Memory |
| 给 Encoder 加了 Causal Mask | 源句理解差 | 源句是完整给定的，不需要遮 | Encoder 只用 Padding Mask |
| Cross-Attn 加 Causal Mask | 概念错误/形状不匹配 | mask 应作用在源句 PAD 维度，不是目标位置 | 只加源句 Padding Mask |
| 目标句忘记右移加 `<BOS>` | 训练标签错位 | 位置 $t$ 的输入就是答案本身 | 输入右移一位，首位补 `<BOS>` |
| 推理时每步重算 Encoder | 生成极慢 | Memory 不随生成变化 | Encoder 前向一次，缓存 Memory |
| 深层堆叠 + Post-Norm + 大学习率 | 训练发散 | Post-Norm 梯度不稳 | Noam warmup 调度，或改 Pre-Norm |
| 只给 Encoder 加位置编码 | 生成词序混乱 | Decoder 同样需要位置信息 | 两侧输入都加 Sinusoidal PE |
| 推理用 Teacher Forcing | 离线指标好、线上差 | 训练分布与生成分布不一致（exposure bias） | 推理时用自回归 + Beam Search |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| Encoder | 双向注意力读源句，产出 Memory（逐词精读笔记） |
| Memory | Encoder 输出 $[L_{src}, 512]$，Cross-Attention 的 K/V 来源 |
| 双向注意力 | 源句所有词互相可见，无 Causal Mask |
| Cross-Attention | Q 来自 Decoder、K/V 来自 Encoder 的"查笔记"机制 |
| 软对齐 | Cross-Attention 长方形权重矩阵，自动学出的词对齐 |
| Post-LayerNorm | 先残差相加再归一化（原始论文），深层难训 |
| Sinusoidal PE | 固定正余弦位置编码，加法注入 Embedding |
| Teacher Forcing | 训练时喂真实答案的右移序列，并行预测下一个词 |
| 右移 + `<BOS>` | Decoder 输入比目标句多一个起始符、少一个 `<EOS>` |
| KV Cache | Memory 算一次 + Decoder K/V 逐步追加的推理加速 |
| Beam Search | 每步保留多条候选句，最终取总分最高 |
| Label Smoothing | 标签软化防过度自信，指标以任务质量为准 |

---

## 相关笔记

- [[Transformer完整流程详解]] — Decoder-Only 主流架构（本文的对照组，先读它）
- [[Self-Attention数学推导]] — Q/K/V 的数学本质
- [[位置编码详解]] — Sinusoidal vs Learned vs RoPE vs ALiBi
- [[BERT vs GPT]] — Encoder-Only / Decoder-Only 之争
- [[BatchNorm详解]] — LayerNorm 与 BatchNorm 的区别
- [[反向传播详解]] — 梯度如何穿过 Cross-Attention 流回 Encoder
- [[Jev决策模型完整流程详解]] — "只用 Prefill、砍掉 Decode"的决策模型：Encoder 侧的极端用法
- [[优化器对比]] — Adam 与 Noam 学习率调度
- [[激活函数对比]] — ReLU 到 SwiGLU 的演进
- [[ResNet详解]] — Post/Pre-Norm 之争与残差思想的呼应
- [[ViT完整流程详解]] — Encoder 结构搬到视觉
- [[大模型完整生命周期-从训练到使用]] — KV Cache 与推理部署
- [[强化学习在机器人中的应用]] — VLA 模型中的 Cross-Attention 注入
