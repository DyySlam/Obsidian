---
tags:
  - 深度学习
  - Transformer
  - Attention
  - 数学
  - 基础
created: 2026-07-22
aliases:
  - 自注意力数学
  - QKV推导
  - Attention数学
  - Scaled Dot-Product Attention
---

# Self-Attention 数学推导

> [!abstract] 概述
> Self-Attention（自注意力）是 [[Transformer完整流程详解|Transformer]] 架构的核心机制，它允许序列中每个位置直接关注序列中所有其他位置，从而捕捉长程依赖关系。与 RNN 依赖逐步传递、CNN 依赖局部感受野不同，Self-Attention 的最大路径长度为 $O(1)$，任意两个位置都能在一层内交互。
>
> 本笔记从**数学角度**完整推导 Scaled Dot-Product Attention 的每一个公式，覆盖：相似度计算、缩放因子的方差推导、Softmax 归一化的理论依据、多头注意力的维度不变性证明、注意力矩阵的性质、反向传播梯度公式、三种 Attention 变体的数学区别、复杂度分析以及高效 Attention 方法。
>
> **核心类比**：运镜小车的多传感器信息融合——每个传感器发出查询（Query），其他传感器广播自己的标签（Key），系统根据匹配度从对应传感器读取数据（Value），最终融合出该传感器的环境感知。

---

## 1. 从信息检索角度理解 Attention

### 1.1 数据库查询类比

在信息检索（Information Retrieval）中，一次查询的流程为：

1. 用户提交一个 **Query**（查询词）
2. 系统在数据库中检索所有文档的 **Key**（索引/关键词）
3. 计算 Query 与每个 Key 的相似度
4. 按相似度加权取出对应的 **Value**（文档内容）

Attention 机制完全继承了这一范式，但将其推广为**可微的、端到端学习**的软检索：

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

### 1.2 多传感器信息融合类比

> [!tip] 运镜小车类比
> 想象一辆运镜小车装配了多个传感器（激光雷达、摄像头、毫米波雷达等）：
> - **Query（查询）**：每个传感器发出"我现在需要什么信息"的查询信号
> - **Key（键）**：其他传感器广播自己的标签"我有什么类型的数据"
> - **Value（值）**：根据 Query 与 Key 的匹配度，从对应传感器读取实际数据
> - **注意力权重**：匹配度越高，读取的数据占比越大
> - **加权融合**：最终每个传感器得到一个融合了全车传感器信息的综合感知

| 概念 | 数据库检索 | 传感器融合 | Attention |
|------|-----------|-----------|-----------|
| Query | 搜索词 | 传感器查询信号 | $Q = X W^Q$ |
| Key | 文档索引 | 传感器标签 | $K = X W^K$ |
| Value | 文档内容 | 传感器数据 | $V = X W^V$ |
| 相似度 | TF-IDF / BM25 | 信号匹配度 | $QK^\top$ |
| 检索方式 | 硬选择 Top-K | 硬决策 | 软加权（Softmax） |

### 1.3 从输入到 QKV 的线性投影

给定输入序列 $X \in \mathbb{R}^{L \times d}$（$L$ 为序列长度，$d$ 为模型维度），通过三个可学习的参数矩阵投影：

$$
Q = X W^Q, \quad K = X W^K, \quad V = X W^V
$$

其中 $W^Q \in \mathbb{R}^{d \times d_k}$，$W^K \in \mathbb{R}^{d \times d_k}$，$W^V \in \mathbb{R}^{d \times d_v}$。

> [!note] 为什么需要三个不同的投影矩阵？
> 如果 $W^Q = W^K = W^V$，则 $Q = K = V = X$，注意力退化为 $XX^\top$，即原始输入的自相似矩阵，失去了"以不同视角看待同一信息"的能力。三个独立投影让模型学会：用 $W^Q$ 提取"需要什么"，用 $W^K$ 提取"提供什么标识"，用 $W^V$ 提取"实际传递什么内容"。

---

## 2. 注意力公式的逐步推导

### 2.1 相似度计算 $QK^\top$

#### 2.1.1 为什么用点积作为相似度度量

计算 Query 与所有 Key 的相似度，本质是求 $Q$ 的每一行 $q_i \in \mathbb{R}^{d_k}$ 与 $K$ 的每一行 $k_j \in \mathbb{R}^{d_k}$ 之间的相似度。

$$
S_{ij} = q_i \cdot k_j = \sum_{t=1}^{d_k} q_{it} \, k_{jt}
$$

矩阵形式：

$$
S = Q K^\top \in \mathbb{R}^{L \times L}
$$

**为什么选点积而非余弦相似度或欧氏距离？**

| 度量方式 | 公式 | 优点 | 缺点 |
|---------|------|------|------|
| 点积 | $q \cdot k$ | 计算高效（一次矩阵乘法）、可微、与线性投影自然兼容 | 受向量模长影响 |
| 余弦相似度 | $\frac{q \cdot k}{\|q\|\|k\|}$ | 对模长不敏感 | 需额外归一化，梯度复杂 |
| 欧氏距离 | $\|q - k\|^2$ | 直观 | 展开后含 $q^2 + k^2$ 交叉项，计算不简洁 |

> [!important] 点积的几何意义
> 点积 $q \cdot k = \|q\|\|k\|\cos\theta$。当 $q$ 与 $k$ 方向越一致（$\cos\theta \to 1$），点积越大，相似度越高。这正是"匹配"的几何含义。由于 $Q, K$ 经过独立线性投影，模型可以通过学习 $W^Q, W^K$ 隐式地控制模长和方向，因此无需显式归一化。

#### 2.1.2 计算复杂度

$QK^\top$ 的计算量为 $O(L^2 d_k)$，因为结果矩阵大小为 $L \times L$，每个元素需要 $d_k$ 次乘加。

### 2.2 缩放因子 $\sqrt{d_k}$ 的方差推导

这是 Attention 公式中最精妙的数学细节之一。

#### 2.2.1 问题：为什么需要缩放？

假设 $q, k \in \mathbb{R}^{d_k}$ 的各分量独立同分布，均值为 0，方差为 1：

$$
q_i \sim \mathcal{N}(0, 1), \quad k_i \sim \mathcal{N}(0, 1), \quad \text{独立}
$$

点积为：

$$
s = q \cdot k = \sum_{i=1}^{d_k} q_i k_i
$$

#### 2.2.2 方差推导

**均值：**

$$
\mathbb{E}[s] = \mathbb{E}\!\left[\sum_{i=1}^{d_k} q_i k_i\right] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = \sum_{i=1}^{d_k} 0 \cdot 0 = 0
$$

**方差：** 由于 $q_i, k_i$ 相互独立，利用 $\text{Var}(XY) = \mathbb{E}[X^2]\mathbb{E}[Y^2] - (\mathbb{E}[X]\mathbb{E}[Y])^2$：

$$
\text{Var}(q_i k_i) = \mathbb{E}[q_i^2]\mathbb{E}[k_i^2] - 0 = 1 \cdot 1 = 1
$$

各 $q_i k_i$ 之间相互独立，因此：

$$
\text{Var}(s) = \text{Var}\!\left(\sum_{i=1}^{d_k} q_i k_i\right) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = \sum_{i=1}^{d_k} 1 = d_k
$$

**标准差：**

$$
\sigma_s = \sqrt{d_k}
$$

> [!warning] 核心问题
> 当 $d_k$ 较大时（如 $d_k = 64$），点积 $s$ 的标准差为 $\sqrt{64} = 8$，点积值很容易达到 $\pm 8$ 甚至更大。这会导致 Softmax 的输入出现极端值。

#### 2.2.3 为什么极端值有害？

Softmax 函数为：

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

当某个 $x_i$ 远大于其他值时（如 $x_i = 20$，其余为 1）：

$$
\text{softmax}(20) \approx 1, \quad \text{softmax}(1) \approx 0
$$

此时注意力分布接近 **one-hot**，梯度几乎为零（Softmax 饱和区），导致：

1. **梯度消失**：反向传播时 $\frac{\partial \text{softmax}}{\partial x}$ 趋近于 0
2. **训练不稳定**：注意力过度集中，信息无法有效融合

> [!tip] 传感器类比：缩放 = 防止传感器读数过大导致判断失真
> 当传感器维度（$d_k$）增多，原始匹配信号 $q \cdot k$ 的幅度会随维度增长而膨胀。如果不缩放，某些传感器的读数会"爆表"，导致系统只信任单一传感器而忽略其他传感器——这就是判断失真。除以 $\sqrt{d_k}$ 将读数归一化回合理范围。

#### 2.2.4 缩放后的方差

除以 $\sqrt{d_k}$ 后：

$$
s' = \frac{s}{\sqrt{d_k}} = \frac{1}{\sqrt{d_k}} \sum_{i=1}^{d_k} q_i k_i
$$

$$
\text{Var}(s') = \frac{1}{d_k} \text{Var}(s) = \frac{d_k}{d_k} = 1, \quad \sigma_{s'} = 1
$$

缩放后，点积的方差稳定为 1，与维度 $d_k$ 无关。

#### 2.2.5 为什么是 $\sqrt{d_k}$ 而不是 $d_k$？

若除以 $d_k$，则 $\text{Var}(s') = \frac{d_k}{d_k^2} = \frac{1}{d_k} \to 0$（当 $d_k$ 大时），信号被过度压缩，所有注意力权重趋近均匀分布 $\frac{1}{L}$，失去区分能力。

除以 $\sqrt{d_k}$ 恰好使方差为 1，是**信息保留与稳定性之间的最优平衡**。

### 2.3 Softmax 归一化

#### 2.3.1 为什么用 Softmax 而非其他归一化？

对缩放后的相似度矩阵的每一行进行归一化，得到注意力权重：

$$
A = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)
$$

即对第 $i$ 行：

$$
A_{ij} = \frac{\exp\!\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right)}{\sum_{m=1}^{L} \exp\!\left(\frac{q_i \cdot k_m}{\sqrt{d_k}}\right)}
$$

满足 $A_{ij} \geq 0$ 且 $\sum_j A_{ij} = 1$（每行构成概率分布）。

**候选归一化方案对比：**

| 方案 | 公式 | 是否非负 | 是否归一化 | 可微 | 对比 |
|------|------|---------|-----------|------|------|
| Softmax | $\frac{e^{x_i}}{\sum e^{x_j}}$ | 是 | 是（和为1） | 是 | **最优** |
| L1 归一化 | $\frac{x_i}{\sum \|x_j\|}$ | 否（可能负） | 是 | 不光滑 | 负值无意义 |
| Sigmoid | $\sigma(x_i)$ | 是 | 否（和不为一） | 是 | 无法构成分布 |
| Hardmax | $\arg\max$ | 是 | 是（one-hot） | 否 | 不可微 |
| 线性归一化 | $\frac{x_i}{\sum x_j}$ | 否 | 是 | 有奇异点 | 负值/除零 |

> [!important] Softmax 的三大优势
> 1. **非负性 + 归一化**：$A_{ij} \geq 0$，$\sum_j A_{ij} = 1$，构成合法的概率分布，可直接解释为"注意力分配比例"
> 2. **可微性**：处处可导，适合反向传播
> 3. **放大差距**：指数函数自动放大较大值的权重，使模型能聚焦关键信息；同时温和（非 one-hot），保留多源信息融合能力

#### 2.3.2 Softmax 的温度参数视角

Softmax 可视为带有温度 $T$ 的玻尔兹曼分布：

$$
A_{ij} = \frac{\exp(x_{ij} / T)}{\sum_m \exp(x_{im} / T)}
$$

缩放因子 $\sqrt{d_k}$ 等价于温度 $T = \sqrt{d_k}$。温度越高，分布越平坦（均匀关注）；温度越低，分布越尖锐（聚焦少数）。

### 2.4 加权求和 $AV$

最终输出为注意力权重对 Value 的加权求和：

$$
\text{Output} = A V \in \mathbb{R}^{L \times d_v}
$$

第 $i$ 个位置的输出：

$$
\text{out}_i = \sum_{j=1}^{L} A_{ij} v_j
$$

即位置 $i$ 的输出是所有位置 Value 的**凸组合**（因为 $A_{ij} \geq 0$，$\sum_j A_{ij} = 1$）。

#### 2.4.1 为什么加权求和而非取 max？

| 方式 | 公式 | 特点 |
|------|------|------|
| 加权求和 | $\sum_j A_{ij} v_j$ | 可微、保留所有信息、凸组合 |
| 取 max | $\max_j (A_{ij} v_j)$ | 不可微（需 Gumbel/straight-through）、信息丢失 |

> [!note] 加权求和的理论优势
> 1. **可微性**：加权求和对 $A$ 和 $V$ 均可微，梯度可顺畅传播
> 2. **信息完整性**：所有位置的 Value 都参与计算，避免硬选择的信息损失
> 3. **凸组合性质**：输出落在 Value 向量的凸包内，数值稳定
> 4. **软路由**：等价于一种"软路由"机制，模型可以学习到混合多个信息源的最佳策略

---

## 3. 多头注意力的数学推导

### 3.1 动机：为什么拆分多头？

单头注意力只能学习一种注意力模式。但语言中的依赖关系是多样的：语法依赖、语义关联、指代消解等需要不同的"关注视角"。

> [!tip] 传感器类比：多头 = 多个不同频道的传感器组并行工作
> 运镜小车上的传感器可以按频段分组：红外组关注热源、可见光组关注纹理、超声波组关注距离。每组独立进行信息融合，最后将各组的感知结果汇总，得到更全面的环境理解。

### 3.2 多头注意力的数学定义

将 $Q, K, V$ 分别投影到 $h$ 个子空间，每个头独立计算 Attention，最后拼接并线性映射回原维度：

$$
\text{head}_i = \text{Attention}(Q W_i^Q, \; K W_i^K, \; V W_i^V)
$$

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) \, W^O
$$

其中：
- $W_i^Q \in \mathbb{R}^{d \times d_k}$，$W_i^K \in \mathbb{R}^{d \times d_k}$，$W_i^V \in \mathbb{R}^{d \times d_v}$
- $W^O \in \mathbb{R}^{(h \cdot d_v) \times d}$
- $d_k = d_v = d / h$

### 3.3 维度不变性证明

> [!important] 维度不变性定理
> 多头注意力输出的维度等于输入维度 $d$，即 $\text{MultiHead}: \mathbb{R}^{L \times d} \to \mathbb{R}^{L \times d}$，与单头注意力维度一致。这使得多头注意力可作为残差连接的模块直接堆叠。

**证明：**

1. 输入：$X \in \mathbb{R}^{L \times d}$

2. 每个头的投影：
   - $Q_i = X W_i^Q \in \mathbb{R}^{L \times d_k}$，其中 $d_k = d/h$
   - $K_i = X W_i^K \in \mathbb{R}^{L \times d_k}$
   - $V_i = X W_i^V \in \mathbb{R}^{L \times d_v}$，其中 $d_v = d/h$

3. 每个头的输出：
   $$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i \in \mathbb{R}^{L \times d_v}$$

4. 拼接：
   $$\text{Concat}(\text{head}_1, \ldots, \text{head}_h) \in \mathbb{R}^{L \times (h \cdot d_v)}$$
   由于 $d_v = d/h$：
   $$h \cdot d_v = h \cdot \frac{d}{h} = d$$
   故拼接结果 $\in \mathbb{R}^{L \times d}$

5. 输出投影：
   $$W^O \in \mathbb{R}^{d \times d}$$
   $$\text{Output} = \text{Concat}(\ldots) \, W^O \in \mathbb{R}^{L \times d} \quad \blacksquare$$

### 3.4 多头拆分示意

```mermaid
graph LR
    X["输入 X<br/>L × d"] --> Q["Q = XW^Q<br/>L × d"]
    X --> K["K = XW^K<br/>L × d"]
    X --> V["V = XW^V<br/>L × d"]
    
    Q --> S1["按列切分"]
    K --> S2["按列切分"]
    V --> S3["按列切分"]
    
    S1 --> Q1["Q_1<br/>L × d/h"]
    S1 --> Q2["Q_2<br/>L × d/h"]
    S1 --> Qh["... Q_h<br/>L × d/h"]
    
    S2 --> K1["K_1"]
    S2 --> K2["K_2"]
    S2 --> Kh["... K_h"]
    
    S3 --> V1["V_1"]
    S3 --> V2["V_2"]
    S3 --> Vh["... V_h"]
    
    Q1 & K1 & V1 --> H1["head_1 = Attn(Q_1,K_1,V_1)<br/>L × d/h"]
    Q2 & K2 & V2 --> H2["head_2 = Attn(Q_2,K_2,V_2)<br/>L × d/h"]
    Qh & Kh & Vh --> Hh["head_h = Attn(Q_h,K_h,V_h)<br/>L × d/h"]
    
    H1 & H2 & Hh --> CAT["Concat<br/>L × d"]
    CAT --> WO["× W^O<br/>d × d"]
    WO --> OUT["输出<br/>L × d"]
    
    style X fill:#e1f5fe
    style OUT fill:#e8f5e9
    style H1 fill:#fff3e0
    style H2 fill:#fff3e0
    style Hh fill:#fff3e0
```

### 3.5 计算量分析

| 配置 | 参数量 | 计算量 |
|------|--------|--------|
| 单头 ($d$) | $3 \times d \times d = 3d^2$ | $O(L^2 d)$ |
| 多头 ($h$ 个头, 每头 $d/h$) | $h \times 3 \times d \times \frac{d}{h} + d^2 = 4d^2$ | $O(L^2 d)$ |

> [!note] 关键结论
> 多头注意力的计算量与单头注意力**同阶**（均为 $O(L^2 d)$），但参数量从 $3d^2$ 增加到 $4d^2$（多了 $W^O$）。多头的代价主要在参数和内存，而非计算量。

---

## 4. 注意力矩阵的性质分析

注意力矩阵 $A = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{L \times L}$ 具有以下重要性质。

### 4.1 行和为 1（随机矩阵性质）

$$
\forall i: \quad \sum_{j=1}^{L} A_{ij} = 1
$$

这是 Softmax 沿最后一维归一化的直接结果。$A$ 是一个**行随机矩阵**（row-stochastic matrix），每行构成一个概率分布。

> [!important] 物理意义
> 每个位置将"注意力预算"（总和为 1）分配给所有位置。这意味着注意力是一种**零和资源分配**——关注某处多了，关注其他地方必然减少。

### 4.2 每个位置的注意力分布

第 $i$ 行 $A_{i,:}$ 表示位置 $i$ 对所有位置的关注分布：

- **对角线 $A_{ii}$**：自关注权重，反映位置对自身信息的保留程度
- **熵 $H(A_{i,:}) = -\sum_j A_{ij} \log A_{ij}$**：衡量注意力的分散程度
  - 熵高 → 均匀关注（信息融合广泛）
  - 熵低 → 聚焦少数（信息选择性强）

### 4.3 稀疏性

虽然理论上 $A$ 是稠密的（所有元素非零），但实践中注意力分布往往**近似稀疏**：

$$
A_{ij} \approx 0 \quad \text{对大多数 } j
$$

原因：Softmax 的指数放大效应使少数大值占据绝大部分权重。这为 Sparse Attention 和 Linear Attention 提供了理论基础。

### 4.4 注意力矩阵的谱性质

由于 $A$ 是行随机矩阵：
- 最大特征值 $\lambda_1 = 1$（对应特征向量 $\mathbf{1}$）
- 其余特征值 $|\lambda_i| \leq 1$
- $A^t$（$t$ 次幂）表示 $t$ 步信息传播，趋近于稳态分布

---

## 5. Attention 的梯度推导

考虑前向传播：

$$
S = \frac{QK^\top}{\sqrt{d_k}}, \quad A = \text{softmax}(S), \quad O = AV
$$

### 5.1 Softmax 的雅可比矩阵

Softmax 输出对输入的偏导：

$$
\frac{\partial A_{ij}}{\partial S_{ik}} = A_{ij}(\delta_{jk} - A_{ik})
$$

其中 $\delta_{jk}$ 为 Kronecker delta。注意 Softmax 沿行操作，因此 $\frac{\partial A_{ij}}{\partial S_{mk}} = 0$ 当 $i \neq m$。

矩阵形式（对第 $i$ 行）：

$$
\frac{\partial A_{i,:}}{\partial S_{i,:}} = \text{diag}(A_{i,:}) - A_{i,:} A_{i,:}^\top
$$

### 5.2 反向传播完整推导

设损失函数为 $\mathcal{L}$，已知上游梯度 $\frac{\partial \mathcal{L}}{\partial O} \in \mathbb{R}^{L \times d_v}$。

**步骤 1：对 $A$ 的梯度**

$$
O = AV \implies \frac{\partial \mathcal{L}}{\partial A} = \frac{\partial \mathcal{L}}{\partial O} V^\top \in \mathbb{R}^{L \times L}
$$

**步骤 2：对 $V$ 的梯度**

$$
\frac{\partial \mathcal{L}}{\partial V} = A^\top \frac{\partial \mathcal{L}}{\partial O} \in \mathbb{R}^{L \times d_v}
$$

**步骤 3：对 $S$ 的梯度（通过 Softmax）**

利用 Softmax 雅可比矩阵，对第 $i$ 行：

$$
\frac{\partial \mathcal{L}}{\partial S_{ij}} = \sum_k \frac{\partial \mathcal{L}}{\partial A_{ik}} \cdot A_{ik}(\delta_{kj} - A_{ij})
$$

化简：

$$
\frac{\partial \mathcal{L}}{\partial S_{ij}} = A_{ij} \left( \frac{\partial \mathcal{L}}{\partial A_{ij}} - \sum_k \frac{\partial \mathcal{L}}{\partial A_{ik}} A_{ik} \right)
$$

矩阵形式（逐行）：

$$
\frac{\partial \mathcal{L}}{\partial S} = A \odot \left( \frac{\partial \mathcal{L}}{\partial A} - \left( \frac{\partial \mathcal{L}}{\partial A} \odot A \right) \mathbf{1}\mathbf{1}^\top \right)
$$

其中 $\odot$ 为逐元素乘法，$\mathbf{1}\mathbf{1}^\top$ 对每行求和并广播。

**步骤 4：对 $Q$ 和 $K$ 的梯度**

$$
S = \frac{QK^\top}{\sqrt{d_k}} \implies \frac{\partial \mathcal{L}}{\partial Q} = \frac{1}{\sqrt{d_k}} \frac{\partial \mathcal{L}}{\partial S} K, \quad \frac{\partial \mathcal{L}}{\partial K} = \frac{1}{\sqrt{d_k}} \left(\frac{\partial \mathcal{L}}{\partial S}\right)^\top Q
$$

### 5.3 梯度流示意

```mermaid
graph BT
    L["损失 L"] --> dO["∂L/∂O"]
    dO --> dA["∂L/∂A = (∂L/∂O) Vᵀ"]
    dO --> dV["∂L/∂V = Aᵀ (∂L/∂O)"]
    dA --> dS["∂L/∂S (经 Softmax 雅可比)"]
    dS --> dQ["∂L/∂Q = (1/√d_k) (∂L/∂S) K"]
    dS --> dK["∂L/∂K = (1/√d_k) (∂L/∂S)ᵀ Q"]
    
    O["O = AV"] -.-> dO
    A["A = softmax(S)"] -.-> dA
    S["S = QKᵀ/√d_k"] -.-> dS
    
    style L fill:#ffcdd2
    style dQ fill:#c8e6c9
    style dK fill:#c8e6c9
    style dV fill:#c8e6c9
```

> [!note] 缩放因子在梯度中的作用
> 梯度中出现了 $\frac{1}{\sqrt{d_k}}$ 因子。当 $d_k$ 大时，$\frac{1}{\sqrt{d_k}}$ 衰减了 $Q, K$ 的梯度幅度。这与前向传播中缩放防止 Softmax 饱和的作用相呼应——既稳定前向，也稳定反向。详见 [[反向传播详解]]。

---

## 6. 自注意力 vs 交叉注意力 vs 掩码注意力

### 6.1 三种 Attention 变体的数学定义

| 变体 | Q 来源 | K, V 来源 | 掩码 | 公式 |
|------|--------|----------|------|------|
| Self-Attention | $X$ | $X$（同源） | 无 | $\text{Attn}(XW^Q, XW^K, XW^V)$ |
| Cross-Attention | $X_1$ | $X_2$（异源） | 无 | $\text{Attn}(X_1 W^Q, X_2 W^K, X_2 W^V)$ |
| Masked (Causal) Attention | $X$ | $X$（同源） | 因果掩码 | $\text{Attn}(XW^Q, XW^K, XW^V, M)$ |

### 6.2 自注意力（Self-Attention）

$Q, K, V$ 均来自同一输入序列：

$$
Q = X W^Q, \quad K = X W^K, \quad V = X W^V
$$

每个位置可以关注所有位置（包括自身和未来），适用于 **Encoder**。

### 6.3 交叉注意力（Cross-Attention）

$Q$ 来自一个序列，$K, V$ 来自另一个序列：

$$
Q = X_{\text{dec}} W^Q, \quad K = X_{\text{enc}} W^K, \quad V = X_{\text{enc}} W^V
$$

注意力矩阵 $A \in \mathbb{R}^{L_{\text{dec}} \times L_{\text{enc}}}$，形状为矩形。适用于 **Decoder 的 Encoder-Decoder Attention**、多模态融合（如 CLIP、Stable Diffusion 的 cross-attention）。

### 6.4 掩码注意力（Masked Self-Attention）

在自注意力基础上引入因果掩码 $M$，防止位置关注未来：

$$
M_{ij} = \begin{cases} 0 & \text{if } i \geq j \text{（允许关注）} \\ -\infty & \text{if } i < j \text{（禁止关注）} \end{cases}
$$

$$
A = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)
$$

> [!important] 为什么用 $-\infty$ 而非 0？
> $\exp(-\infty) = 0$，加上 $-\infty$ 后该位置的 Softmax 权重精确为 0，彻底屏蔽未来信息。若加 0 则不影响原值，无法屏蔽。这保证了自回归生成的因果性。

### 6.5 三种变体的注意力矩阵形状对比

```mermaid
graph TD
    subgraph Self["Self-Attention"]
        SA["A ∈ ℝ^{L×L}<br/>方阵，全连通"]
    end
    subgraph Cross["Cross-Attention"]
        CA["A ∈ ℝ^{L_dec×L_enc}<br/>矩形矩阵"]
    end
    subgraph Masked["Masked Attention"]
        MA["A ∈ ℝ^{L×L}<br/>下三角，上三角为0"]
    end
    
    style SA fill:#e3f2fd
    style CA fill:#f3e5f5
    style MA fill:#fff3e0
```

---

## 7. Attention 复杂度分析

### 7.1 标准 Self-Attention 的复杂度

对于序列长度 $L$、模型维度 $d$：

| 操作 | 时间复杂度 | 空间复杂度 |
|------|-----------|-----------|
| $Q = XW^Q$ 等 | $O(Ld^2)$ | $O(Ld)$ |
| $S = QK^\top$ | $O(L^2 d)$ | $O(L^2)$ |
| $A = \text{softmax}(S)$ | $O(L^2)$ | $O(L^2)$ |
| $O = AV$ | $O(L^2 d)$ | $O(Ld)$ |
| **总计** | $O(L^2 d + Ld^2)$ | $O(L^2 + Ld)$ |

当 $L \gg d$ 时，**$O(L^2)$ 的项主导**，这是 Attention 处理长序列的瓶颈。

### 7.2 与 RNN / CNN 的复杂度对比

| 模型 | 每层计算复杂度 | 序列操作数 | 最大路径长度 | 并行性 |
|------|--------------|-----------|------------|--------|
| Self-Attention | $O(L^2 d)$ | $O(1)$ | $O(1)$ | 完全并行 |
| RNN | $O(L d^2)$ | $O(L)$ | $O(L)$ | 不可并行 |
| Convolutional | $O(k L d^2)$ | $O(1)$ | $O(\log_k L)$ | 完全并行 |
| Self-Attention (restricted) | $O(r L d)$ | $O(1)$ | $O(L/r)$ | 完全并行 |

> [!note] 关键权衡
> - **Self-Attention**：计算量随序列长度平方增长，但任意两位置直接交互（路径长度 $O(1)$），完全可并行
> - **RNN**：计算量与长度线性，但必须顺序处理（路径长度 $O(L)$），无法并行
> - **CNN**：计算量线性，可并行，但感受野受卷积核大小限制（需多层才能覆盖全序列）

### 7.3 复杂度对比图

```mermaid
graph LR
    subgraph 复杂度随序列长度增长
        A["L=128<br/>Self-Attn: 1×"] --> B["L=512<br/>Self-Attn: 16×"]
        B --> C["L=2048<br/>Self-Attn: 256×"]
        C --> D["L=8192<br/>Self-Attn: 4096×"]
    end
    
    subgraph RNN线性增长
        R1["L=128<br/>RNN: 1×"] --> R2["L=8192<br/>RNN: 64×"]
    end
    
    style D fill:#ffcdd2
    style R2 fill:#c8e6c9
```

---

## 8. 高效 Attention 方法简介

为解决 $O(L^2)$ 瓶颈，研究者提出了多种高效 Attention 方法。

### 8.1 Flash Attention

**核心思想**：利用 GPU 内存层次结构（SRAM vs HBM），通过分块计算（tiling）减少 HBM 读写次数，避免实例化完整的 $L \times L$ 注意力矩阵。

**数学等价性**：Flash Attention 计算结果与标准 Attention **完全一致**（精确，非近似），只是通过分块 + 在线 Softmax 算法优化了内存访问模式。

**在线 Softmax**：将 Softmax 分三趟流式计算（当前最大值、指数和、加权值），合并为单趟，支持分块处理。

$$
m_{\text{new}} = \max(m_{\text{old}}, m_{\text{block}}), \quad \ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{m_{\text{block}} - m_{\text{new}}} \ell_{\text{block}}
$$

**复杂度**：时间 $O(L^2 d)$（不变），空间 $O(L)$（从 $O(L^2)$ 降至线性）。

### 8.2 Linear Attention

**核心思想**：将 Softmax 核函数 $\exp(q \cdot k)$ 替换为可分解的特征映射 $\phi(\cdot)$，使得：

$$
\text{Attention}(Q,K,V) = \phi(Q)(\phi(K)^\top V) \quad \text{(而非 } \phi(Q)\phi(K)^\top V\text{)}
$$

利用矩阵乘法结合律，先计算 $\phi(K)^\top V \in \mathbb{R}^{d \times d}$（与 $L$ 无关），再乘 $\phi(Q)$。

**复杂度**：时间 $O(L d^2)$，空间 $O(Ld)$。当 $d < L$ 时优于标准 Attention。

**代价**：近似计算，表达能力下降。

### 8.3 Sparse Attention

**核心思想**：只计算注意力矩阵的稀疏子集，如局部窗口 + 少量全局 token。

**模式示例**：
- **Local window**：每个位置只关注附近 $w$ 个位置
- **Strided**：每隔 $s$ 个位置取一个全局关注点
- **BigBird**：随机 + 窗口 + 全局的混合模式

**复杂度**：$O(r L d)$，$r$ 为每个位置的平均关注数。

### 8.4 方法对比

| 方法 | 时间 | 空间 | 精确性 | 适用场景 |
|------|------|------|--------|---------|
| 标准 Attention | $O(L^2 d)$ | $O(L^2)$ | 精确 | 短序列 |
| Flash Attention | $O(L^2 d)$ | $O(L)$ | 精确 | 中长序列（GPU） |
| Linear Attention | $O(L d^2)$ | $O(Ld)$ | 近似 | 长序列、$d \ll L$ |
| Sparse Attention | $O(r L d)$ | $O(rL)$ | 近似 | 超长序列 |

---

## 9. PyTorch 代码实现

### 9.1 从头实现 Scaled Dot-Product Attention

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Scaled Dot-Product Attention
    Args:
        Q: (batch, ..., L_q, d_k)
        K: (batch, ..., L_k, d_k)
        V: (batch, ..., L_k, d_v)
        mask: (batch, ..., L_q, L_k) 或可广播, 0表示屏蔽
    Returns:
        output: (batch, ..., L_q, d_v)
        attention_weights: (batch, ..., L_q, L_k)
    """
    d_k = Q.size(-1)
    # 1. 相似度计算
    scores = torch.matmul(Q, K.transpose(-2, -1))  # (..., L_q, L_k)
    # 2. 缩放
    scores = scores / math.sqrt(d_k)
    # 3. 应用掩码（将屏蔽位置设为 -inf）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    # 4. Softmax 归一化
    attention_weights = F.softmax(scores, dim=-1)  # (..., L_q, L_k)
    # 5. 加权求和
    output = torch.matmul(attention_weights, V)  # (..., L_q, d_v)
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 四个线性投影：W^Q, W^K, W^V, W^O
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, x, mask=None):
        """
        Args:
            x: (batch, L, d_model)
            mask: (batch, 1, L, L) 可选
        Returns:
            output: (batch, L, d_model)
            attn_weights: (batch, num_heads, L, L)
        """
        batch_size, L, _ = x.shape
        
        # 线性投影
        Q = self.W_q(x)  # (batch, L, d_model)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # 拆分多头: (batch, L, d_model) -> (batch, L, h, d_k) -> (batch, h, L, d_k)
        Q = Q.view(batch_size, L, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, L, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, L, self.num_heads, self.d_k).transpose(1, 2)
        
        # 计算注意力
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)
        
        # 合并多头: (batch, h, L, d_k) -> (batch, L, h, d_k) -> (batch, L, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, L, self.d_model)
        
        # 输出投影
        output = self.W_o(attn_output)
        return output, attn_weights
```

### 9.2 梯度验证

```python
def verify_attention_gradients():
    """验证 Attention 的梯度计算是否正确（使用 torch.autograd.gradcheck）"""
    torch.manual_seed(42)
    L, d_k, d_v = 4, 3, 5
    
    # 创建需要梯度的输入（double 精度用于 gradcheck）
    Q = torch.randn(L, d_k, dtype=torch.double, requires_grad=True)
    K = torch.randn(L, d_k, dtype=torch.double, requires_grad=True)
    V = torch.randn(L, d_v, dtype=torch.double, requires_grad=True)
    
    def attention_func(q, k, v):
        output, _ = scaled_dot_product_attention(q, k, v)
        return output
    
    # gradcheck 验证解析梯度与数值梯度是否一致
    check = torch.autograd.gradcheck(
        attention_func, (Q, K, V), eps=1e-6, atol=1e-4
    )
    print(f"梯度验证通过: {check}")
    return check


def analyze_softmax_gradient_saturation():
    """演示 Softmax 梯度饱和现象"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # 模拟不同尺度的输入
    scales = [1, 5, 10, 20]
    fig, axes = plt.subplots(1, len(scales), figsize=(16, 4))
    
    for ax, scale in zip(axes, scales):
        x = torch.tensor([1.0, 2.0, 3.0]) * scale
        x.requires_grad_(True)
        
        # Softmax
        p = F.softmax(x, dim=0)
        loss = p.sum()  # 求和使梯度回传
        loss.backward()
        
        # 注意力分布和梯度
        ax.bar(['pos1', 'pos2', 'pos3'], p.detach().numpy(), 
               alpha=0.5, label='Attention', color='steelblue')
        ax.bar(['pos1', 'pos2', 'pos3'], x.grad.numpy(), 
               alpha=0.5, label='Gradient', color='coral')
        ax.set_title(f'Scale={scale}\n(max weight={p.max():.4f})')
        ax.legend()
        ax.set_ylim(-0.3, 1.1)
    
    plt.suptitle('Softmax 梯度饱和：输入尺度越大，分布越尖锐，梯度越小', fontsize=12)
    plt.tight_layout()
    plt.savefig('attention_gradient_saturation.png', dpi=150)
    print("已保存: attention_gradient_saturation.png")


if __name__ == "__main__":
    # 1. 基本功能测试
    print("=== 基本功能测试 ===")
    mha = MultiHeadAttention(d_model=64, num_heads=8)
    x = torch.randn(2, 10, 64)  # batch=2, L=10, d=64
    output, weights = mha(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}  (应为 (2, 10, 64))")
    print(f"注意力权重形状: {weights.shape}  (应为 (2, 8, 10, 10))")
    print(f"行和验证: {weights.sum(dim=-1)[0, 0]}  (应接近全1)")
    
    # 2. 因果掩码测试
    print("\n=== 因果掩码测试 ===")
    L = 5
    causal_mask = torch.tril(torch.ones(L, L)).bool()
    causal_mask = causal_mask.view(1, 1, L, L)
    output_masked, weights_masked = mha(x[:1, :L], mask=causal_mask)
    upper_tri = weights_masked[0, 0].triu(diagonal=1)
    print(f"上三角（应为全0）: max={upper_tri.max():.6f}")
    
    # 3. 梯度验证
    print("\n=== 梯度验证 ===")
    verify_attention_gradients()
    
    # 4. 梯度饱和可视化
    print("\n=== 梯度饱和可视化 ===")
    analyze_softmax_gradient_saturation()
```

### 9.3 注意力可视化

```python
def visualize_attention(attention_weights, tokens=None, head_idx=0, title="Attention Map"):
    """可视化注意力矩阵"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 取第一个样本、指定头
    attn = attention_weights[0, head_idx].detach().numpy()
    L = attn.shape[0]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attn, cmap='hot', aspect='auto', vmin=0, vmax=attn.max())
    
    if tokens:
        ax.set_xticks(range(L))
        ax.set_yticks(range(L))
        ax.set_xticklabels(tokens, rotation=45, ha='right')
        ax.set_yticklabels(tokens)
    
    ax.set_xlabel('Key Position (被关注)')
    ax.set_ylabel('Query Position (关注者)')
    ax.set_title(f'{title} (Head {head_idx})')
    plt.colorbar(im, ax=ax, label='Attention Weight')
    plt.tight_layout()
    plt.savefig('attention_visualization.png', dpi=150)
    print("已保存: attention_visualization.png")
```

---

## 10. 常见陷阱与解决方案

| 陷阱 | 现象 | 原因 | 解决方案 |
|------|------|------|---------|
| 忘记缩放 | 训练 loss 不下降、注意力极度集中 | $d_k$ 大时点积过大，Softmax 饱和 | 严格使用 $\frac{1}{\sqrt{d_k}}$ 缩放 |
| 掩码用 0 而非 $-\infty$ | 因果性被破坏，未来信息泄露 | $\exp(0)=1$，0 不屏蔽 | 用 `masked_fill(mask==0, -inf)` |
| 多头维度不整除 | 报错或维度错误 | $d_{\text{model}}$ 不能被 $h$ 整除 | 确保 $d_{\text{model}} \bmod h = 0$ |
| 注意力退化 | 所有权重接近 $\frac{1}{L}$（均匀分布） | 缩放过度或初始化不当 | 检查缩放因子、调整初始化 |
| 数值溢出 | Softmax 出现 NaN | 输入过大，$\exp$ 溢出 | 使用 LogSumExp 稳定 Softmax |
| 训练时不用 Dropout | 过拟合、注意力过度集中 | 注意力权重过于自信 | 对注意力权重施加 Dropout |
| 混淆 QKV 来源 | 交叉注意力效果差 | 错误地将 Q 也设为编码器输出 | Cross-Attn 中 Q 来自 Decoder |
| 梯度消失 | 深层 Transformer 不收敛 | Softmax 饱和 + 残差不足 | 检查残差连接、Pre-Norm 架构 |
| 显存爆炸 | 长序列 OOM | $O(L^2)$ 注意力矩阵 | 使用 Flash Attention 或分块 |
| 位置编码缺失 | 模型无法区分位置顺序 | Self-Attention 是排列不变的 | 添加位置编码（详见 [[位置编码详解]]） |

---

## 11. 关键概念速查表

| 概念 | 公式 / 定义 | 要点 |
|------|------------|------|
| Scaled Dot-Product Attention | $\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$ | 核心公式 |
| 缩放因子 | $\frac{1}{\sqrt{d_k}}$ | 使点积方差为 1，防止 Softmax 饱和 |
| QKV 投影 | $Q{=}XW^Q, K{=}XW^K, V{=}XW^V$ | 从同一输入学习不同视角 |
| Softmax 雅可比 | $\frac{\partial A_{ij}}{\partial S_{ik}} = A_{ij}(\delta_{jk}{-}A_{ik})$ | 梯度推导关键 |
| 多头注意力 | $\text{Concat}(\text{head}_1,...,\text{head}_h)W^O$ | 多视角并行，维度不变 |
| 维度不变性 | $h \cdot d_v = d$ | 拼接后维度恢复为 $d$ |
| 因果掩码 | $M_{ij} = -\infty \text{ if } i < j$ | 保证自回归因果性 |
| 行随机矩阵 | $\sum_j A_{ij} = 1$ | 注意力预算零和分配 |
| 时间复杂度 | $O(L^2 d)$ | 长序列瓶颈 |
| 空间复杂度 | $O(L^2)$ | 注意力矩阵存储 |
| Flash Attention | 分块 + 在线 Softmax | 精确、$O(L)$ 空间 |
| Linear Attention | $\phi(Q)(\phi(K)^\top V)$ | $O(Ld^2)$，近似 |
| Cross-Attention | $Q{\neq}K,V$（异源） | 多模态/编码器-解码器 |
| 注意力熵 | $H = -\sum_j A_{ij}\log A_{ij}$ | 衡量关注分散程度 |

---

## 12. 下一步学习

> [!summary] 学习路径
> 本笔记完成了 Self-Attention 的完整数学推导。以下是建议的后续学习方向：

1. **[[Transformer完整流程详解]]** — 将 Attention 嵌入完整的 Transformer 架构（Encoder-Decoder、残差连接、LayerNorm、FFN），理解各组件如何协同工作

2. **[[ViT完整流程详解]]** — Attention 在视觉领域的应用，理解 Patch Embedding、Class Token、图像分类流程

3. **[[位置编码详解]]** — Self-Attention 本身是排列不变的，位置编码如何注入位置信息（正弦编码、可学习编码、RoPE、ALiBi）

4. **[[反向传播详解]]** — 深入理解 Attention 梯度在深层网络中的传播行为，残差连接与 LayerNorm 对梯度流的 stabilize 作用

```mermaid
graph LR
    SA["Self-Attention 数学推导<br/>(本笔记)"] --> T["[[Transformer完整流程详解]]"]
    SA --> PE["[[位置编码详解]]"]
    SA --> BP["[[反向传播详解]]"]
    T --> ViT["[[ViT完整流程详解]]"]
    
    style SA fill:#e8f5e9
    style T fill:#e3f2fd
    style ViT fill:#f3e5f5
    style PE fill:#fff3e0
    style BP fill:#fce4ec
```

---

> [!quote] 参考文献
> - Vaswani et al., "Attention Is All You Need", NeurIPS 2017
> - Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention", NeurIPS 2022
> - Katharopoulos et al., "Linear Transformers", ICML 2020
> - Child et al., "Generating Long Sequences with Sparse Transformers", arXiv 2019
