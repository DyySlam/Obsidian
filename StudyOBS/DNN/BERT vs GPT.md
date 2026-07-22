---
tags:
  - 深度学习
  - Transformer
  - BERT
  - GPT
  - NLP
  - 基础
created: 2026-07-22
aliases:
  - Encoder-Only
  - Decoder-Only
  - 预训练模型
  - BERT vs GPT对比
---

# BERT vs GPT

> [!abstract] 概述
> BERT 和 GPT 是基于 [[Transformer完整流程详解]] 的两大预训练语言模型流派。BERT 采用 Encoder-Only 架构，通过双向注意力"看全貌"来理解语言；GPT 采用 Decoder-Only 架构，通过单向掩码注意力"看过去"来生成语言。两者分别代表了 NLP 领域的"理解"与"生成"两大方向。本笔记系统对比两者的架构、预训练任务、适用场景及演进路线。
>
> **类比理解**：
> - **BERT = 运镜小车回放完整视频做分析**：小车把整段视频都拍完了，现在倒带回放，分析师可以任意快进、倒退、暂停，从全局视角分析每一帧与其他所有帧的关系——这就是**双向**注意力。
> - **GPT = 运镜小车实时拍摄边拍边预测**：小车正在行驶中实时录制，摄影师只能根据已经拍到的画面（过去）预测下一帧会发生什么，无法看到未来——这就是**单向**注意力。
> - **MLM = 视频中随机遮挡几帧，猜被遮挡的内容**：分析师把回放视频里随机几帧用马赛克遮住，根据前后文猜这些帧拍的是什么。
> - **自回归 = 一帧一帧往后预测**：摄影师根据已拍的所有画面，预测下一帧，再根据下一帧预测下下一帧，逐帧生成。

---

## 1. Transformer 三大架构流派

Transformer 原始论文（《Attention Is All You Need》, 2017）采用 Encoder-Decoder 架构。后续研究根据只保留 Encoder、只保留 Decoder 或同时保留两者，衍生出三大流派：

| 流派 | 代表模型 | 核心特点 | 典型应用 |
|------|---------|---------|---------|
| Encoder-Only | BERT, RoBERTa, DeBERTa | 双向注意力，看全句 | 文本理解、分类、NER |
| Decoder-Only | GPT 系列, LLaMA | 单向掩码注意力，自回归 | 文本生成、对话 |
| Encoder-Decoder | T5, BART, 原始 Transformer | 编码器理解 + 解码器生成 | 翻译、摘要 |

```mermaid
graph TB
    subgraph Encoder-Only["Encoder-Only（BERT 系）"]
        direction TB
        E1["输入序列<br/>完整可见"] --> E2["Encoder × N<br/>双向 Self-Attention"]
        E2 --> E3["上下文表征<br/>每个 token 看到全局"]
    end

    subgraph Decoder-Only["Decoder-Only（GPT 系）"]
        direction TB
        D1["输入序列<br/>只能看过去"] --> D2["Decoder × N<br/>单向 Masked Self-Attention"]
        D2 --> D3["自回归生成<br/>逐 token 预测"]
    end

    subgraph Encoder-Decoder["Encoder-Decoder（T5/BART）"]
        direction TB
        ED1["源序列"] --> ED2["Encoder<br/>双向理解"]
        ED3["目标序列<br/>已生成部分"] --> ED4["Decoder<br/>单向 + 交叉注意力"]
        ED2 --> ED4
        ED4 --> ED5["生成下一个 token"]
    end
```

> [!tip] 核心区别
> 三大流派的本质差异在于 **Attention Mask 的形状**：
> - Encoder-Only：无掩码，全矩阵可见（双向）
> - Decoder-Only：下三角掩码，只能看到当前位置及之前（单向）
> - Encoder-Decoder：解码器自身单向 + 对编码器输出做交叉注意力（双向看源序列）

---

## 2. BERT 详解

### 2.1 架构：只用 Encoder，双向 Attention

**BERT**（**B**idirectional **E**ncoder **R**epresentations from **T**ransformers）由 Google 于 2018 年提出，只使用 Transformer 的 Encoder 部分。

**类比**：BERT 就像运镜小车把整段视频拍完后回放，分析师可以同时看到每一帧的前后所有帧，从而做出最全面的分析判断。

**架构细节**：

- **输入表示**：Token Embedding + Segment Embedding + Position Embedding 三者相加
- **Encoder 层堆叠**：
  - BERT-Base：12 层，隐藏维度 768，12 个注意力头，约 110M 参数
  - BERT-Large：24 层，隐藏维度 1024，16 个注意力头，约 340M 参数
- **双向 Self-Attention**：每个 token 可以同时关注序列中所有 token（包括左侧和右侧），不存在方向限制

```mermaid
graph LR
    subgraph BERT输入["BERT 输入表示"]
        T["Token Embedding"] --> S["+ 求和"]
        Seg["Segment Embedding"] --> S
        P["Position Embedding"] --> S
        S --> N["Encoder Block × N"]
    end
    subgraph EncoderBlock["单个 Encoder Block"]
        M1["Multi-Head Self-Attention<br/>（双向，无掩码）"] --> A1["Add &amp; LayerNorm"]
        A1 --> F1["Feed-Forward Network"]
        F1 --> A2["Add &amp; LayerNorm"]
    end
    N --> EncoderBlock
    EncoderBlock --> Out["上下文表征<br/>[CLS] h1 h2 ... hn"]
```

> [!note] [CLS] token 的作用
> BERT 在每个输入序列开头添加一个特殊的 `[CLS]`（Classification）token。经过多层 Encoder 后，`[CLS]` 的最终隐藏状态聚合了整个序列的信息，专门用于分类任务（如情感分析、句子关系判断）。

### 2.2 预训练任务

BERT 采用两个预训练任务的联合训练：

#### 任务一：MLM（Masked Language Model，掩码语言模型）

**类比**：MLM 就像视频中随机遮挡几帧，让你根据前后画面猜被遮挡的内容。

**做法**：
1. 对输入序列中 **15%** 的 token 进行掩码处理
2. 这 15% 中：
   - **80%** 替换为 `[MASK]` 特殊标记
   - **10%** 替换为词表中随机 token
   - **10%** 保持不变
3. 模型只对这些被选中的位置计算损失，预测原始 token

$$\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid x_{\setminus \mathcal{M}})$$

其中 $\mathcal{M}$ 是被掩码的位置集合，$x_{\setminus \mathcal{M}}$ 是未被掩码的所有 token。

> [!important] 为什么不全用 [MASK]？
> 80%/10%/10% 的混合策略是为了缓解预训练与微调时的不一致：微调阶段真实数据中不会出现 `[MASK]` 标记。引入随机替换和保持不变，迫使模型不能简单依赖 `[MASK]` 标记，而要学习真正的上下文表征。

#### 任务二：NSP（Next Sentence Prediction，下一句预测）

**做法**：
1. 输入两个句子 A 和 B
2. 50% 的情况下 B 确实是 A 的下一句（正样本）
3. 50% 的情况下 B 是从语料中随机采样的（负样本）
4. 使用 `[CLS]` 的输出做二分类，预测 B 是否为 A 的下一句

$$\mathcal{L}_{\text{NSP}} = -\left[ y \log p + (1-y) \log(1-p) \right]$$

**总损失**：$\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}$

> [!warning] NSP 的争议
> RoBERTa 研究发现 NSP 任务的效果存疑——去除 NSP 后模型在某些任务上反而更好。后续模型（如 RoBERTa）已弃用 NSP。NSP 被认为过于简单，模型可能仅靠主题匹配就能判断，学不到真正的句子关系。

### 2.3 下游任务（Fine-tuning）

BERT 预训练完成后，通过在输出层添加任务特定的头（Head），在少量标注数据上微调即可适配多种下游任务：

| 下游任务 | 输入形式 | 输出层设计 | 使用表示 |
|---------|---------|-----------|---------|
| 文本分类（情感分析等） | 单句 / 句对 | `[CLS]` + Linear + Softmax | `[CLS]` 隐藏向量 |
| 命名实体识别（NER） | 单句 | 每个 token + Linear + CRF | 每个 token 隐藏向量 |
| 问答系统（SQuAD） | 问题 + 段落 | 预测答案起止位置 | 每个 token 隐藏向量 |
| 句子关系判断（MNLI） | 句对 | `[CLS]` + Linear + Softmax | `[CLS]` 隐藏向量 |

```mermaid
graph TB
    subgraph 微调范式["BERT 微调范式"]
        P["预训练 BERT<br/>MLM + NSP"] --> FT["冻结/微调 BERT 主体"]
        FT --> H["添加任务特定 Head"]
        H --> T1["分类任务"]
        H --> T2["Token 级任务<br/>NER/QA"]
    end
```

---

## 3. GPT 详解

### 3.1 架构：只用 Decoder，单向 Masked Attention

**GPT**（**G**enerative **P**re-trained **T**ransformer）由 OpenAI 提出，只使用 Transformer 的 Decoder 部分（但去除了交叉注意力，因为没有 Encoder）。

**类比**：GPT 就像运镜小车实时拍摄，摄影师只能根据已经拍到的画面（过去帧）来预测下一帧，永远无法偷看未来。这就是"自回归"生成方式。

**架构细节**：

- **输入表示**：Token Embedding + Position Embedding（GPT 使用可学习的位置编码）
- **Decoder 层堆叠**（无交叉注意力）：
  - GPT-1：12 层，768 维，12 头，约 117M 参数
- **单向 Masked Self-Attention**：通过下三角掩码矩阵，确保位置 $i$ 只能关注位置 $\leq i$ 的 token

```mermaid
graph LR
    subgraph GPT输入["GPT 输入表示"]
        T2["Token Embedding"] --> S2["+ 求和"]
        P2["Position Embedding<br/>（可学习）"] --> S2
        S2 --> N2["Decoder Block × N"]
    end
    subgraph DecoderBlock["单个 Decoder Block"]
        M2["Masked Multi-Head<br/>Self-Attention<br/>（单向，下三角掩码）"] --> A3["Add &amp; LayerNorm"]
        A3 --> F2["Feed-Forward Network"]
        F2 --> A4["Add &amp; LayerNorm"]
    end
    N2 --> DecoderBlock
    DecoderBlock --> Out2["Logits<br/>预测下一个 token"]
    Out2 --> SM["Softmax"]
    SM --> Next["下一个 token 概率分布"]
```

> [!note] GPT 为什么去掉交叉注意力？
> 原始 Transformer Decoder 有三个子层：Masked Self-Attention、Cross-Attention（关注 Encoder 输出）、FFN。GPT 只做语言建模（不需要源序列），因此去掉了 Cross-Attention，每个 Decoder Block 只剩 Masked Self-Attention 和 FFN。

### 3.2 预训练任务：自回归语言模型

**类比**：自回归就像一帧一帧往后预测——根据已拍的所有画面，预测下一帧，再把这帧加入画面，继续预测下下一帧。

**做法**：给定文本序列 $x_1, x_2, \ldots, x_T$，最大化每个位置给定前文的条件概率：

$$\mathcal{L}_{\text{LM}} = \sum_{t=1}^{T} \log P(x_t \mid x_1, x_2, \ldots, x_{t-1})$$

由于使用了下三角掩码，位置 $t$ 的预测只能依赖于 $x_1, \ldots, x_{t-1}$，**永远不会看到未来 token**。

**生成过程（自回归）**：

$$x_t = \arg\max_{w} P(w \mid x_1, \ldots, x_{t-1}; \theta)$$

每生成一个 token，就将其拼接到输入末尾，作为下一步的输入，循环往复。

```mermaid
graph LR
    A["输入: BOS"] --> B["预测: 我"]
    B --> C["输入: BOS 我"]
    C --> D["预测: 爱"]
    D --> E["输入: BOS 我 爱"]
    E --> F["预测: 学习"]
    F --> G["输入: BOS 我 爱 学习"]
    G --> H["预测: EOS"]
```

### 3.3 下游任务

GPT 系列的下游适配方式经历了从"微调"到"提示"的演进：

| 方式 | 描述 | 代表模型 | 数据需求 |
|------|------|---------|---------|
| Fine-tuning | 在标注数据上更新所有参数 | GPT-1, GPT-2 | 需要大量标注数据 |
| Zero-shot | 不给示例，直接用指令描述任务 | GPT-2, GPT-3 | 零标注数据 |
| Few-shot | 给几个示例作为上下文引导 | GPT-3 | 极少（几个示例） |
| In-context Learning | 在上下文中给出任务格式和示例 | GPT-3+ | 无需梯度更新 |

```mermaid
graph TB
    subgraph GPT演进["GPT 下游适配演进"]
        FT["Fine-tuning<br/>GPT-1<br/>需要标注数据 + 梯度更新"] 
        ZS["Zero-shot<br/>GPT-2<br/>仅指令，零样本"]
        FS["Few-shot<br/>GPT-3<br/>指令 + 少量示例"]
        ICL["In-context Learning<br/>GPT-3.5/4<br/>上下文中学习"]
        FT --> ZS --> FS --> ICL
    end
```

> [!tip] Zero-shot vs Few-shot
> - **Zero-shot**：直接给模型一个指令，如"将以下英文翻译为中文：Hello"——模型直接输出结果。
> - **Few-shot**：先给几个输入-输出示例，如"猫→cat, 狗→dog, 鸟→bird, 鱼→"，模型根据示例推断要翻译并输出"fish"。

---

## 4. BERT vs GPT 核心对比

| 对比维度 | BERT | GPT |
|---------|------|-----|
| **架构** | Encoder-Only | Decoder-Only |
| **Attention 方向** | 双向（全矩阵可见） | 单向（下三角掩码） |
| **预训练任务** | MLM + NSP | 自回归语言模型（预测下一词） |
| **训练目标** | 理解（填空） | 生成（续写） |
| **能否看到未来 token** | 能（双向注意力） | 不能（掩码约束） |
| **推理方式** | 一次性编码整个序列 | 自回归逐 token 生成 |
| **推理速度** | 快（单次前向传播） | 慢（需逐 token 生成，无并行） |
| **擅长任务** | 分类、NER、问答、句子关系 | 文本生成、对话、摘要、翻译 |
| **不擅长任务** | 文本生成（无自回归能力） | 需要双向理解的任务 |
| **参数规模** | 110M ~ 340M（原始） | 117M ~ 1.7T+（GPT 系列） |
| **微调方式** | 任务特定 Head + 全参数微调 | 提示工程 / 少样本 / 微调 |
| **输出** | 固定长度上下文向量 | 变长生成序列 |
| **位置编码** | 正弦/余弦（固定） | 可学习位置编码 |
| **[CLS] / [MASK] token** | 有 | 无 |
| **提出团队** | Google（2018） | OpenAI（2018~） |
| **核心思想** | 深度双向理解 | 大规模自回归生成 |

> [!abstract] 一句话总结
> **BERT 像开卷考试的学生**——可以翻阅所有参考资料（双向），回答理解类问题；**GPT 像即兴演讲者**——只能根据已经说出的话（单向），现场组织语言继续讲下去。

---

## 5. 双向 vs 单向 Attention 的本质区别

### 5.1 注意力矩阵对比

```mermaid
graph TB
    subgraph 双向["BERT 双向注意力矩阵（全可见）"]
        direction TB
        note1["✓ = 可见　✗ = 遮蔽"]
        B1["     x1  x2  x3  x4"]
        B2["x1   ✓   ✓   ✓   ✓"]
        B3["x2   ✓   ✓   ✓   ✓"]
        B4["x3   ✓   ✓   ✓   ✓"]
        B5["x4   ✓   ✓   ✓   ✓"]
    end
    subgraph 单向["GPT 单向掩码矩阵（下三角）"]
        direction TB
        note2["✓ = 可见　✗ = 遮蔽"]
        G1["     x1  x2  x3  x4"]
        G2["x1   ✓   ✗   ✗   ✗"]
        G3["x2   ✓   ✓   ✗   ✗"]
        G4["x3   ✓   ✓   ✓   ✗"]
        G5["x4   ✓   ✓   ✓   ✓"]
    end
```

**解读**：
- **BERT**：每个 token（行）都能看到所有位置（列），矩阵全是 ✓，这是**双向**注意力。$x_1$ 能看到 $x_4$，$x_4$ 也能看到 $x_1$。
- **GPT**：位置 $i$ 只能看到位置 $\leq i$ 的 token，形成下三角矩阵。$x_1$ 看不到 $x_2$，$x_4$ 能看到 $x_1, x_2, x_3$ 但看不到任何未来。

### 5.2 数学解释

#### BERT 的双向注意力

BERT 的 Self-Attention 不施加掩码，注意力权重矩阵 $A$ 的每个元素都参与计算：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

对于位置 $i$ 的输出：

$$h_i = \sum_{j=1}^{n} \alpha_{ij} v_j, \quad \alpha_{ij} = \frac{\exp\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right)}{\sum_{j'=1}^{n} \exp\left(\frac{q_i \cdot k_{j'}}{\sqrt{d_k}}\right)}$$

其中 $j$ 的取值范围是 $\{1, 2, \ldots, n\}$，即 **所有位置**——包括 $j > i$（未来）和 $j < i$（过去）。这就是 BERT 能"看到未来"的原因。

#### GPT 的单向注意力

GPT 在 softmax 之前施加下三角掩码矩阵 $M$，将未来位置的注意力分数设为 $-\infty$：

$$\text{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$

其中掩码矩阵定义为：

$$M_{ij} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}$$

因此位置 $i$ 的输出：

$$h_i = \sum_{j=1}^{i} \alpha_{ij} v_j, \quad \alpha_{ij} = \begin{cases} \frac{\exp\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right)}{\sum_{j'=1}^{i} \exp\left(\frac{q_i \cdot k_{j'}}{\sqrt{d_k}}\right)} & \text{if } j \leq i \\ 0 & \text{if } j > i \end{cases}$$

$j$ 的取值范围被限制为 $\{1, 2, \ldots, i\}$，**不包含任何 $j > i$ 的未来位置**。softmax 后未来位置的权重为 0（因为 $e^{-\infty} = 0$）。

> [!important] 本质区别
> - BERT 的注意力矩阵是 **稠密全矩阵**，每个 token 聚合全局信息——适合**理解**。
> - GPT 的注意力矩阵是 **下三角矩阵**，每个 token 只聚合历史信息——适合**生成**（避免"作弊"看到答案）。
>
> 如果 GPT 不加掩码（变成双向），预测下一个词时就能看到答案，训练就失去意义了——这就像考试时偷看了后面的答案。

---

## 6. GPT 系列演进

```mermaid
timeline
    title GPT 系列演进时间线
    2018 : GPT-1 : 117M 参数 : 证明预训练+微调范式可行
    2019 : GPT-2 : 1.5B 参数 : Zero-shot, 去除微调
    2020 : GPT-3 : 175B 参数 : Few-shot / In-context Learning
    2023 : GPT-4 : 参数未公开 : 多模态, RLHF, 推理增强
```

| 模型 | 年份 | 参数量 | 训练数据 | 关键改进 | 核心能力 |
|------|------|--------|---------|---------|---------|
| GPT-1 | 2018 | 117M | BookCorpus（约 5GB） | 首创"预训练 + 微调"范式 | 微调后在多项任务超越当时 SOTA |
| GPT-2 | 2019 | 1.5B | WebText（约 40GB） | 去除微调，探索 Zero-shot；规模扩大 10 倍 | 零样本生成连贯长文本 |
| GPT-3 | 2020 | 175B | 混合语料（约 570GB） | Few-shot / In-context Learning；规模扩大 100 倍 | 少样本学习，涌现能力出现 |
| GPT-3.5 | 2022 | ~175B | RLHF 对齐训练 | 人类反馈强化学习（ChatGPT） | 对话能力飞跃，指令遵循 |
| GPT-4 | 2023 | 未公开（推测万亿级） | 多模态数据 + RLHF | 多模态输入（图像+文本）；推理增强 | 复杂推理、代码、多模态理解 |

> [!note] 涌现能力（Emergent Abilities）
> GPT-3 的一个重要发现是"涌现能力"——当模型规模超过某个阈值后，会突然展现出小模型不具备的能力（如少样本推理、算术、代码生成）。这支持了"规模即能力"（Scaling Law）的观点。

---

## 7. BERT 系列演进

```mermaid
timeline
    title BERT 系列演进时间线
    2018 : BERT : 110M/340M : 双向 MLM + NSP
    2019 : RoBERTa : 同规模 : 去除 NSP, 更大数据, 动态掩码
    2019 : ALBERT : 12M : 参数共享, 因式分解, 参数量大降
    2020 : DeBERTa : 同规模 : 解耦注意力, 增强型掩码解码器
```

| 模型 | 年份 | 参数量 | 关键改进 | 核心创新 |
|------|------|--------|---------|---------|
| BERT | 2018 | 110M / 340M | 双向 Encoder + MLM + NSP | 开创双向预训练语言模型 |
| RoBERTa | 2019 | 同 BERT | 去除 NSP；动态掩码（每轮不同）；更大批量、更多数据、更长训练 | 证明 BERT 被严重低估，纯靠训练策略就能大幅提升 |
| ALBERT | 2019 | 12M（Base） | Embedding 因式分解；跨层参数共享；用 SOP 替代 NSP | 大幅减少参数量，内存友好 |
| DeBERTa | 2020 | 同 BERT | 解耦注意力（内容和位置分离计算）；增强型掩码解码器（绝对位置融入最后一层） | 位置信息处理更优，多项 NLU 基准 SOTA |
| ELECTRA | 2020 | 同 BERT | 替换 token 检测（RTD）替代 MLM；判别式预训练 | 训练效率高，同等算力下效果更好 |

> [!tip] RoBERTa 的启示
> RoBERTa（**R**obustly **O**ptimized **BERT** **A**pproach）没有改变 BERT 的架构，仅通过更充分的训练（更大批量、更多数据、更长训练时间、动态掩码、去除 NSP）就显著超越了 BERT。这告诉我们：**有时候不是架构不够好，而是训练不够充分**。

---

## 8. 如何选择

| 任务类型 | 推荐模型流派 | 具体推荐 | 理由 |
|---------|------------|---------|------|
| 文本分类（情感、主题） | Encoder-Only | BERT / RoBERTa / DeBERTa | 双向理解全局语义，分类头简单高效 |
| 命名实体识别（NER） | Encoder-Only | BERT / RoBERTa | 需要每个 token 看到上下文判断实体边界 |
| 抽取式问答 | Encoder-Only | BERT / DeBERTa | 需要双向理解问题和段落，定位答案 |
| 句子关系判断（NLI） | Encoder-Only | RoBERTa / DeBERTa | 需要理解两句之间的逻辑关系 |
| 文本生成（续写、创作） | Decoder-Only | GPT 系列 / LLaMA | 自回归生成，天然适合续写 |
| 对话 / 聊天 | Decoder-Only | GPT-4 / 对话模型 | 多轮交互，生成式回复 |
| 摘要生成 | Encoder-Decoder 或 Decoder-Only | BART / T5 / GPT | 理解长文 + 生成摘要 |
| 机器翻译 | Encoder-Decoder | T5 / Marian / NLLB | 源语言理解 + 目标语言生成 |
| 代码生成 | Decoder-Only | GPT-4 / Code LLaMA | 自回归生成代码，Few-shot 引导 |
| 通用 NLU 基准刷分 | Encoder-Only | DeBERTa-v3 | NLU 基准上持续 SOTA |

> [!tip] 选择原则
> - 需要理解全文再做判断 → **Encoder-Only（BERT 系）**
> - 需要生成新文本 → **Decoder-Only（GPT 系）**
> - 需要先理解再生成（翻译、摘要）→ **Encoder-Decoder（T5/BART）**
> - 数据少、要灵活 → 大规模 Decoder-Only 的 Few-shot 能力
> - 资源有限 → ALBERT（参数少）或蒸馏模型（DistilBERT）

---

## 9. PyTorch 代码示例

### 9.1 简化版 BERT Encoder（双向注意力）

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleBERTEncoder(nn.Module):
    """简化版 BERT Encoder：双向 Self-Attention"""

    def __init__(self, vocab_size=30000, d_model=768, n_heads=12,
                 d_ff=3072, n_layers=12, max_len=512):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.seg_emb = nn.Embedding(2, d_model)  # Segment embedding

        self.layers = nn.ModuleList([
            BERTEncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, input_ids, token_type_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        # 三种 embedding 相加
        x = self.token_emb(input_ids) + self.pos_emb(positions) + self.seg_emb(token_type_ids)

        for layer in self.layers:
            x = layer(x, attention_mask)  # 双向注意力，无因果掩码

        return self.layer_norm(x)


class BERTEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x, padding_mask=None):
        # 关键：双向注意力，不传因果掩码
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=padding_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x
```

### 9.2 简化版 GPT Decoder（单向掩码注意力）

```python
class SimpleGPTDecoder(nn.Module):
    """简化版 GPT Decoder：单向 Masked Self-Attention"""

    def __init__(self, vocab_size=30000, d_model=768, n_heads=12,
                 d_ff=3072, n_layers=12, max_len=1024):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)  # 可学习位置编码

        self.layers = nn.ModuleList([
            GPTDecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        self.layer_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # 语言建模头

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        x = self.token_emb(input_ids) + self.pos_emb(positions)

        for layer in self.layers:
            x = layer(x)  # 单向掩码注意力

        x = self.layer_norm(x)
        logits = self.lm_head(x)  # 预测每个位置的下一个 token
        return logits


class GPTDecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        seq_len = x.size(1)
        # 关键区别：生成下三角因果掩码
        # 上三角为 True（被遮蔽），下三角为 False（可见）
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1
        )

        # 单向注意力：使用因果掩码
        attn_out, _ = self.self_attn(x, x, x, attn_mask=causal_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x


# ========== 对比使用 ==========
if __name__ == "__main__":
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))

    # BERT：双向，一次性编码
    bert = SimpleBERTEncoder(vocab_size=30000)
    token_type_ids = torch.zeros_like(input_ids)
    bert_output = bert(input_ids, token_type_ids)
    print(f"BERT 输出形状: {bert_output.shape}")  # [2, 10, 768]

    # GPT：单向，自回归生成
    gpt = SimpleGPTDecoder(vocab_size=30000)
    gpt_logits = gpt(input_ids)
    print(f"GPT 输出形状: {gpt_logits.shape}")  # [2, 10, 30000]
    # 取最后一个位置的 logits 预测下一个 token
    next_token_logits = gpt_logits[:, -1, :]  # [2, 30000]
    next_token = next_token_logits.argmax(dim=-1)  # [2]
    print(f"GPT 预测的下一个 token: {next_token}")
```

> [!important] 代码中的核心区别
> ```python
> # BERT：双向注意力，不传因果掩码
> self.self_attn(x, x, x, key_padding_mask=padding_mask)
>
> # GPT：单向注意力，传入下三角因果掩码
> causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
> self.self_attn(x, x, x, attn_mask=causal_mask)
> ```
> 一行掩码代码的差别，决定了模型是"理解"还是"生成"。

---

## 10. 常见误区与澄清

| 常见误区 | 澄清 | 说明 |
|---------|------|------|
| "BERT 不能生成文本" | 部分正确 | BERT 原生设计用于理解，但有变体（如 BART、MASS）基于 Encoder 做生成；BERT 本身可通过迭代式 MLM 勉强生成，但效果远不如自回归模型 |
| "GPT 不能理解文本" | 错误 | GPT 在大规模预训练后也具备强大的理解能力，Few-shot 表现可媲美甚至超越 BERT 微调，只是架构上不是为双向理解优化的 |
| "双向一定比单向好" | 错误 | 双向适合理解任务，单向适合生成任务。生成时必须单向，否则会"偷看答案" |
| "GPT 只能生成，不能做分类" | 错误 | GPT 通过 Few-shot / Fine-tuning 也能做分类，且大模型 zero-shot 分类效果很强 |
| "BERT 参数太少，能力不如 GPT" | 片面 | 参数量不等于能力，任务匹配更重要。在 NLU 基准上 DeBERTa 仍优于大得多的 GPT 模型 |
| "MLM 就是完形填空，没什么技术含量" | 错误 | MLM 的掩码策略、比例、动态掩码都对效果有显著影响，是 BERT 成功的关键之一 |
| "GPT 的 Scaling Law 说明只要堆参数就行" | 片面 | 数据质量、训练策略、对齐方法（RLHF）同样关键，盲目堆参数收益递减 |
| "自回归模型生成慢，所以不好" | 片面 | 生成速度确实是短板，但可通过 KV Cache、Speculative Decoding 等技术优化 |
| "BERT 的双向注意力在生成时是优势" | 错误 | 生成任务需要因果性（不能看到未来），双向注意力在生成时反而是障碍 |
| "Encoder-Decoder 已经过时" | 错误 | T5、BART 在翻译、摘要等 seq2seq 任务上仍有优势；Flan-T5 等在指令微调上也表现优异 |

> [!warning] 特别澄清：BERT 能不能"生成"？
> BERT 理论上可以通过反复掩码-预测的方式生成文本（类似扩散模型的思路），但这种方式效率极低且效果差。BERT 的 `[MASK]` 标记在推理时引入了分布不匹配问题。需要生成任务时，应选择 GPT 系或 BART/T5 等 Encoder-Decoder 模型。

---

## 11. 关键概念速查表

| 概念 | 全称 / 含义 | 所属模型 | 一句话解释 |
|------|------------|---------|-----------|
| MLM | Masked Language Model | BERT | 随机遮挡部分 token，根据上下文预测被遮挡内容 |
| NSP | Next Sentence Prediction | BERT | 预测两个句子是否相邻 |
| SOP | Sentence Order Prediction | ALBERT | 预测两个句子的先后顺序（替代 NSP） |
| RTD | Replaced Token Detection | ELECTRA | 判断每个 token 是否被替换（判别式预训练） |
| LM | Language Model | GPT | 预测下一个 token 的概率分布 |
| 自回归 | Autoregressive | GPT | 根据已生成内容逐 token 生成新内容 |
| Causal Mask | 因果掩码 / 下三角掩码 | GPT | 确保位置 i 只能看到 ≤ i 的位置 |
| [CLS] | Classification Token | BERT | 序列开头的特殊 token，用于分类任务 |
| [MASK] | 掩码标记 | BERT | MLM 中替代被遮挡 token 的特殊标记 |
| In-context Learning | 上下文学习 | GPT-3 | 通过上下文中的示例学习任务，无需梯度更新 |
| Few-shot | 少样本学习 | GPT-3 | 给少量示例引导模型完成任务 |
| Zero-shot | 零样本学习 | GPT-2/3 | 仅给指令，不给示例 |
| RLHF | 人类反馈强化学习 | GPT-3.5/4 | 用人类偏好训练奖励模型，强化学习对齐 |
| Scaling Law | 缩放定律 | GPT 系列 | 模型能力随参数/数据/算力呈幂律增长 |
| 涌现能力 | Emergent Abilities | GPT-3+ | 大模型突然展现的小模型不具备的能力 |
| KV Cache | 键值缓存 | GPT 系列 | 缓存已计算的 Key/Value，加速自回归生成 |
| Embedding 因式分解 | Factorized Embedding | ALBERT | 将词嵌入分解为低维再映射，减少参数 |
| 解耦注意力 | Disentangled Attention | DeBERTa | 内容和位置分别计算注意力再组合 |

---

## 12. 下一步学习

> [!next] 延伸阅读
> 本笔记是 Transformer 生态学习的一部分，建议按以下顺序继续深入：
>
> 1. **[[Transformer完整流程详解]]** —— 理解 BERT 和 GPT 的共同基础：Self-Attention、Multi-Head Attention、位置编码、Encoder/Decoder 的完整流程
> 2. **[[Self-Attention数学推导]]** —— 深入理解 $Q, K, V$ 矩阵的数学推导，为何除以 $\sqrt{d_k}$，以及缩放点积注意力的几何意义
> 3. **[[位置编码详解]]** —— 正弦位置编码 vs 可学习位置编码 vs 相对位置编码（ALiBi、RoPE），为什么 GPT 和 BERT 选择不同
> 4. **[[ViT完整流程详解]]** —— Transformer 架构如何迁移到视觉领域，ViT 如何将图像转为序列并用 Encoder 处理

---

> [!quote] 总结
> BERT 与 GPT 的分歧，本质是 **"理解优先"还是"生成优先"** 的架构选择。BERT 用双向注意力换来深度理解能力，适合判别式任务；GPT 用单向掩码换来自回归生成能力，适合生成式任务。两者没有绝对优劣，只有任务匹配。随着模型规模增长，GPT 系列展现出强大的通用能力（Few-shot、涌现能力），但在特定 NLU 基准上，Encoder-Only 模型（如 DeBERTa）仍然保持优势。理解两者的差异与联系，是掌握现代 NLP 的关键基础。
