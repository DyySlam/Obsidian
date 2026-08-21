---
title: Transformer 完整流程：从文本、逐层 Shape 到训练与推理
aliases:
  - Transformer完整流程详解
  - Transformer从输入到输出
tags:
  - ai课程/transformer
  - ai课程/shape
  - ai课程/训练
  - ai课程/推理
status: active
created: 2026-08-12
---

# Transformer 完整流程：从文本、逐层 Shape 到训练与推理

> [!abstract] 这一章解决什么
> 以“我爱深度学习”为贯穿例子，完整走一遍 LLaMA-like Decoder-only Transformer：
>
> 原始文本 → Token → Embedding → RMSNorm → Q/K/V → RoPE → Causal Attention → 多头合并 → SwiGLU → 多层堆叠 → LM Head → 交叉熵 → 反向传播 → AdamW 更新 → Prefill → KV Cache Decode → 采样输出。
>
> 每一步同时回答四个问题：==算什么、为什么、Shape 如何变化、训练和推理有何不同==。

> [!important] 本章的架构口径
> “Transformer”不是唯一固定配置。2017 年原始模型是 Encoder–Decoder、正弦位置编码、Post-LayerNorm 与 ReLU FFN；GPT-2 也不使用 RoPE/RMSNorm/SwiGLU。本章选用的是教学上常见的 **LLaMA-like Decoder-only** 组合：Pre-RMSNorm + RoPE + Causal Self-Attention + SwiGLU。
>
> 这是一条现代 Decoder-only 路线的具体实例，不代表所有 GPT、LLaMA、Qwen 或其他模型的配置完全相同。分析真实模型时应以其配置与实现为准。

---

## 1. 先看完整地图

### 1.1 贯穿全文的符号与配置

| 符号 | 本章取值 | 含义 |
|---|---:|---|
| $B$ | 1 | batch size |
| $T$ | 6 | 输入序列 token 数 |
| $V$ | 50,000 | 词表大小 |
| $d$ | 512 | hidden size / $d_{model}$ |
| $H$ | 8 | Query 头数 |
| $d_h$ | 64 | 每头维度，$d/H$ |
| $d_{ff}$ | 2,048 | SwiGLU 中间维度 |
| $N$ | 6 | Decoder Block 层数 |

为便于阅读，表格有时省略 batch；公式和代码始终保留 batch：

$$
input\_ids\in\mathbb N^{B\times T}=[1,6]
$$

### 1.2 从训练样本到参数更新

```mermaid
flowchart TD
    A["文本：我爱深度学习"] --> B["Tokenizer"]
    B --> C["完整 token 序列 [B,T+1]"]
    C --> D["input_ids [B,T]"]
    C --> E["labels [B,T]"]
    D --> F["Token Embedding [B,T,512]"]
    F --> G["Decoder Block × 6"]
    G --> H["Final RMSNorm [B,T,512]"]
    H --> I["LM Head [B,T,50000]"]
    I --> J["Token Cross Entropy"]
    E --> J
    J --> K["Backward"]
    K --> L["AdamW 参数更新"]
```

### 1.3 一个 Decoder Block 内部

```mermaid
flowchart TD
    X["x [B,T,512]"] --> N1["RMSNorm"]
    N1 --> QKV["Q/K/V 投影"]
    QKV --> R["Q/K 应用 RoPE"]
    R --> A["Causal Multi-Head Attention"]
    A --> O["输出投影 W_O"]
    O --> ADD1["残差：x + Attention(x)"]
    X --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> S["SwiGLU：512 → 2048 → 512"]
    S --> ADD2["残差：h + SwiGLU(h)"]
    ADD1 --> ADD2
    ADD2 --> Y["下一层 [B,T,512]"]
```

> [!note] 为什么每层前后都是 $[B,T,512]$
> Attention 和 FFN 的内部维度可以变化，但每条残差支路回到主干前必须恢复为 $d=512$。这样 $x+f(x)$ 才能逐元素相加，多个 Block 也才能直接串联。

---

## 2. Transformer 相比 RNN 改变了什么

RNN 的隐藏状态递推：

$$
h_t=f(x_tW_x+h_{t-1}W_h+b)
$$

计算 $h_6$ 前必须得到 $h_5$，训练时存在时间步依赖。Self-Attention 则一次构造所有位置之间的相关性矩阵：

$$
S=\frac{QK^\top}{\sqrt{d_h}}
$$

| 对比 | RNN | Transformer Self-Attention |
|---|---|---|
| 训练时 token 并行 | 时间步串行 | 所有已知位置可并行 |
| 两位置的信息路径 | 随距离增长 | 单层 Attention 可直接交互 |
| 顺序来源 | 递推天然含顺序 | 必须显式加入位置机制 |
| 长度复杂度 | 约 $O(T)$ 递推 | 全注意力分数为 $O(T^2)$ |
| 自回归推理 | 串行 | 仍然串行，但可用 KV Cache |

> [!warning] “Transformer 完全并行”只对训练前向成立
> 训练时整段正确答案已经存在，Causal Mask 允许并行计算各位置；生成时下一个 token 尚未产生，仍然必须一步一步 Decode。Transformer 消除了训练时的递推依赖，没有消除自回归生成的因果依赖。

---

## 3. 第 0 步：文本如何变成监督学习样本

### 3.1 Tokenization

为了手算，假设教学 Tokenizer 得到：

```text
"我爱深度学习"
→ ["<BOS>", "我", "爱", "深度", "学习", "<EOS>"]
→ [1, 12, 87, 203, 89, 2]
```

真实 BPE/SentencePiece 的切分取决于具体词表；“深度”可能是一个 token，也可能拆成多个。==token id 只是词表行号，没有大小语义==。

### 3.2 Next-token 样本必须错开一位

完整序列需要 $T+1$ 个 token，才能构造 $T$ 个输入—标签对：

| 位置 | input_ids | labels：下一个 token |
|---:|---|---|
| 0 | BOS | 我 |
| 1 | 我 | 爱 |
| 2 | 爱 | 深度 |
| 3 | 深度 | 学习 |
| 4 | 学习 | EOS |

上表有效长度其实是 5。为了让后续 Shape 固定为 $T=6$，可再放入一个训练 token 或 PAD。工程上常见做法是从长度 $T+1$ 的连续 token 窗口构造：

```python
full = token_stream[start : start + T + 1]  # [T+1]
input_ids = full[:-1]                       # [T]
labels = full[1:]                           # [T]
```

批处理后：

$$
input\_ids:[B,T],\qquad labels:[B,T]
$$

> [!danger] 最常见的标签错误：移位两次
> 如果 Dataset 已经产生了 input_ids 和右移后的 labels，模型或训练循环就不能再次切成 logits[:, :-1] 与 labels[:, 1:]。  
> 本章约定：==Dataset 负责移位；模型收到的 labels 已与 logits 的时间位置一一对应==。

### 3.3 对话 SFT 的差别

预训练通常对所有有效 token 计算 loss；SFT 常只监督 assistant 区域：

```text
system token      label = -100
user token        label = -100
assistant token   label = 下一个真实 token id
PAD               label = -100
```

PyTorch CrossEntropyLoss 的 ignore_index=-100 会跳过这些位置。

---

## 4. 第 1 步：Token Embedding

Embedding 是可学习查表矩阵：

$$
E\in\mathbb R^{V\times d}
=\mathbb R^{50000\times512}
$$

输入 id 形状与输出：

$$
[B,T]=[1,6]
\xrightarrow{\operatorname{Embedding}}
[B,T,d]=[1,6,512]
$$

对 token id 87，实际操作是读取 $E[87,:]$。它等价于 one-hot 向量乘 $E$，但实现不会创建巨大的 one-hot。

| 项目 | Shape | 是否训练 |
|---|---|---|
| input_ids | $[1,6]$ | 否，整数 |
| embedding.weight | $[50000,512]$ | 是 |
| 隐藏状态 $x$ | $[1,6,512]$ | 中间激活 |

参数量：

$$
50000\times512=25,600,000
$$

> [!example] 单个 token 与 batch 的关系
> “爱”的向量是 $[512]$；一句话是 $[6,512]$；一次放入 32 句话则是 $[32,6,512]$。模型层永远在最后一维处理特征，前面的 batch 和 sequence 维负责组织样本与位置。

---

## 5. 第 2 步：Pre-RMSNorm

对每个 token 的 512 维向量独立归一化：

$$
\operatorname{RMSNorm}(x)
=\gamma\odot
\frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2+\epsilon}}
$$

$\gamma\in\mathbb R^{512}$ 为可学习缩放；RMSNorm 不减均值，通常也没有 LayerNorm 中的 $\beta$。

### 5.1 四维缩小手算

为了手算，设：

$$
x=[1,2,-1,0]
$$

均方根：

$$
RMS(x)=\sqrt{\frac{1^2+2^2+(-1)^2+0^2}{4}}
=\sqrt{1.5}\approx1.225
$$

若初始 $\gamma=[1,1,1,1]$：

$$
\operatorname{RMSNorm}(x)
\approx[0.816,1.633,-0.816,0]
$$

Shape 不变：

$$
[1,6,512]\to[1,6,512]
$$

> [!note] Pre-Norm 的残差路径
> Block 计算的是 $x+\operatorname{Attention}(\operatorname{Norm}(x))$。即使 Attention 分支的梯度不稳定，主干仍有一条恒等残差路径。不能把“Pre-Norm 一定优于所有其他方案”当定理，但它是深层 Decoder-only 模型中常见的稳定训练选择。

---

## 6. 第 3 步：Q、K、V 投影

归一化后的隐藏状态记为 $x_n$：

$$
Q=x_nW_Q,\qquad K=x_nW_K,\qquad V=x_nW_V
$$

标准 MHA 教学配置：

| 张量 | 权重 Shape | 输出 Shape |
|---|---|---|
| $Q$ | $W_Q:[512,512]$ | $[1,6,512]$ |
| $K$ | $W_K:[512,512]$ | $[1,6,512]$ |
| $V$ | $W_V:[512,512]$ | $[1,6,512]$ |

> [!example] Q/K/V 到底是什么
> - Query：当前位置希望匹配什么；
> - Key：每个历史位置可按什么被匹配；
> - Value：匹配后真正取回的内容。
>
> Q 和 K 决定“读谁”，V 决定“读到什么”。这是投影空间的功能分工，不代表某个头永远固定学习“语法”或“指代”。

### 6.1 拆成 8 个头

$$
d_h=d/H=512/8=64
$$

以 Q 为例：

$$
[B,T,512]
\xrightarrow{\operatorname{view}}
[B,T,8,64]
\xrightarrow{\operatorname{transpose}}
[B,8,T,64]
=[1,8,6,64]
$$

Q、K、V 都执行同样变换。

> [!warning] transpose 之后的内存
> transpose 只改变 stride 视图，张量往往不连续。合并多头时要使用 reshape，或先 contiguous() 再 view()，否则可能报错。

---

## 7. 第 4 步：RoPE 把相对位置信息放进 Q/K

没有位置机制的 Self-Attention 对位置排列是等变的：交换输入 token，输出也对应交换；它本身无法知道哪个 token 是第 1 个或第 100 个。RoPE 在每个头内按位置旋转 Q 和 K。

### 7.1 二维旋转

将一对维度 $(x_0,x_1)$ 视为二维向量：

$$
R_{\phi}
\begin{bmatrix}x_0\\x_1\end{bmatrix}
=
\begin{bmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{bmatrix}
\begin{bmatrix}x_0\\x_1\end{bmatrix}
$$

位置 $m$ 使用角度 $m\theta_i$。一个 64 维 head 被分成 32 对，每对频率不同。

### 7.2 相对位置为什么出现

位置 $m$ 的 Query 和位置 $n$ 的 Key：

$$
q'_m=R_{m\theta}q_m,\qquad
k'_n=R_{n\theta}k_n
$$

点积：

$$
(q'_m)^\top k'_n
=q_m^\top R_{m\theta}^\top R_{n\theta}k_n
=q_m^\top R_{(n-m)\theta}k_n
$$

旋转部分依赖相对位置 $n-m$。

### 7.3 一个真正的数值例子

设某一对维度：

$$
q=[1,0],\quad k=[1,0],\quad \theta=0.1
$$

Query 在位置 1，Key 在位置 3：

$$
q'=R_{0.1}q,\qquad k'=R_{0.3}k
$$

二者点积：

$$
(q')^\top k'=\cos(0.3-0.1)=\cos(0.2)\approx0.980
$$

若它们整体平移到位置 101 和 103，相对距离仍是 2，这一旋转项仍为 $\cos(0.2)$。

### 7.4 完整 Shape

$$
Q,K:[1,8,6,64]\to[1,8,6,32,2]
\to[1,8,6,64]
$$

V 不旋转，因为位置信息需要影响 Q/K 的匹配分数；被加权取回的内容仍由 V 表示。

> [!warning] 不要把 RoPE 说成“可以无限外推”
> RoPE 提供位置结构，不保证模型在远超训练长度时仍可靠。长上下文还涉及频率缩放、继续训练、数据覆盖、Attention 内核和专项评估。

---

## 8. 第 5 步：Scaled Dot-Product Attention

单个 head：

$$
S=\frac{QK^\top}{\sqrt{d_h}}
$$

Shape：

$$
[B,H,T,d_h]\times[B,H,d_h,T]
\to[B,H,T,T]
$$

本例：

$$
[1,8,6,64]\times[1,8,64,6]
\to[1,8,6,6]
$$

每个 head 得到一个 $6\times6$ 分数矩阵。第 $i$ 行表示第 $i$ 个 Query 对所有 Key 的分数。

### 8.1 为什么除以 $\sqrt{d_h}$

若 Q/K 各维近似独立、均值 0、方差 1，$d_h$ 项点积的方差约为 $d_h$。维度越大，未缩放分数幅度越大，Softmax 越容易饱和。除以 $\sqrt{d_h}$ 把分数拉回较稳定量级。

### 8.2 Causal Mask

$T=6$ 的允许访问关系：

$$
\begin{bmatrix}
1&0&0&0&0&0\\
1&1&0&0&0&0\\
1&1&1&0&0&0\\
1&1&1&1&0&0\\
1&1&1&1&1&0\\
1&1&1&1&1&1
\end{bmatrix}
$$

在 Softmax 前把不允许的位置加 $-\infty$：

$$
A=\operatorname{softmax}(S+M)
$$

上三角的概率因此为 0。第 2 个位置可以看 0、1、2，不能看 3、4、5。

> [!important] Mask 是训练正确性的边界
> 训练时答案整段都在设备上；没有 Causal Mask，模型能直接读到未来答案，loss 会虚假地很低。最可靠的测试不是“能训练”，而是：改变未来 token 后，过去位置的 logits 必须不变。

### 8.3 三个 token、一个 head 的完整手算

为方便计算，将 $d_h$ 缩成 2，先忽略 RoPE：

$$
Q=K=
\begin{bmatrix}
1&0\\
1&1\\
0&1
\end{bmatrix},
\qquad
V=
\begin{bmatrix}
1&0\\
0&2\\
3&1
\end{bmatrix}
$$

缩放后的原始分数：

$$
\frac{QK^\top}{\sqrt2}
=
\begin{bmatrix}
0.707&0.707&0\\
0.707&1.414&0.707\\
0&0.707&0.707
\end{bmatrix}
$$

加入 Causal Mask：

$$
S_M=
\begin{bmatrix}
0.707&-\infty&-\infty\\
0.707&1.414&-\infty\\
0&0.707&0.707
\end{bmatrix}
$$

逐行 Softmax，近似得到：

$$
A\approx
\begin{bmatrix}
1&0&0\\
0.330&0.670&0\\
0.198&0.401&0.401
\end{bmatrix}
$$

乘 V：

$$
O=AV\approx
\begin{bmatrix}
1&0\\
0.330&1.340\\
1.401&1.203
\end{bmatrix}
$$

逐行解释：

- 位置 0 只能读自己，所以输出就是 $v_0$；
- 位置 1 用 0.330 读位置 0、用 0.670 读位置 1；
- 位置 2 可以读全部三个历史位置，得到三者的加权内容。

> [!tip] 到这里必须能独立写出 Shape
> scores 和 weights 都是 $[B,H,T_q,T_k]$；weights 与 V 相乘后，Key 长度 $T_k$ 被消去，输出变成 $[B,H,T_q,d_h]$。

---

## 9. 第 6 步：多头合并与输出投影

每个头独立产生：

$$
O_h:[B,H,T,d_h]=[1,8,6,64]
$$

把 head 维移回 token 后面并拼接：

$$
[1,8,6,64]
\xrightarrow{\operatorname{transpose}}
[1,6,8,64]
\xrightarrow{\operatorname{reshape}}
[1,6,512]
$$

再通过输出投影：

$$
O=Concat(head_1,\ldots,head_8)W_O
$$

$$
W_O:[512,512],\qquad O:[1,6,512]
$$

### 9.1 为什么拼接后还需要 $W_O$

拼接只是把各头结果并排放回 512 维，并没有让不同头的信息重新混合。$W_O$ 学习如何组合各头输出，并恢复到残差主干使用的表示空间。

### 9.2 第一条残差

设 Block 输入为 $x$，Attention 分支输出为 $O$：

$$
h=x+\operatorname{Dropout}(O)
$$

| 张量 | Shape |
|---|---|
| $x$ | $[1,6,512]$ |
| $O$ | $[1,6,512]$ |
| $h$ | $[1,6,512]$ |

残差相加不是拼接；维度不会变成 1024。

---

## 10. 第 7 步：SwiGLU Feed-Forward Network

Attention 在 token 之间搬运信息；FFN 对每个 token 独立进行非线性特征变换。SwiGLU：

$$
g=\operatorname{SiLU}(h_nW_g)
$$

$$
u=h_nW_u
$$

$$
FFN(h_n)=(g\odot u)W_d
$$

其中 $h_n=\operatorname{RMSNorm}(h)$。

### 10.1 Shape 全流程

| 步骤 | 权重 | 输出 |
|---|---|---|
| 输入 | — | $h_n:[1,6,512]$ |
| gate 投影 | $W_g:[512,2048]$ | $g_{pre}:[1,6,2048]$ |
| SiLU | — | $g:[1,6,2048]$ |
| up 投影 | $W_u:[512,2048]$ | $u:[1,6,2048]$ |
| 逐元素门控 | — | $g\odot u:[1,6,2048]$ |
| down 投影 | $W_d:[2048,512]$ | $f:[1,6,512]$ |

SiLU：

$$
\operatorname{SiLU}(z)=z\sigma(z)
$$

门控支路决定哪些特征通过，up 支路承载内容。两者必须同 Shape 才能逐元素相乘。

### 10.2 第二条残差

$$
y=h+\operatorname{Dropout}(f)
$$

$$
[1,6,512]+[1,6,512]\to[1,6,512]
$$

至此一个 Decoder Block 完成。

> [!note] $d_{ff}=2048$ 只是教学配置
> 不同模型会选择不同中间维度，并可能为了参数预算与硬件对齐做取整。看到 SwiGLU 时不要机械假设它一定是 $4d$。

---

## 11. 第 8 步：堆叠 6 层

每层输入输出 Shape 都不变：

```text
Embedding          [1,6,512]
Block 1            [1,6,512]
Block 2            [1,6,512]
Block 3            [1,6,512]
Block 4            [1,6,512]
Block 5            [1,6,512]
Block 6            [1,6,512]
Final RMSNorm      [1,6,512]
```

Shape 没变，语义却在变化：

- 浅层通常更容易表示局部词法和邻近关系；
- 中间层不断组合上下文；
- 深层形成更适合下一个 token 预测的任务表示。

这只是经验性解释，不应把具体功能硬分配给固定层或固定头。

---

## 12. 第 9 步：LM Head 与词表 logits

Final RMSNorm 后：

$$
H:[B,T,d]=[1,6,512]
$$

输出投影：

$$
logits=HW_{vocab}^\top
$$

$$
W_{vocab}:[V,d]=[50000,512]
$$

$$
logits:[B,T,V]=[1,6,50000]
$$

每个位置都有 50,000 个未归一化分数。

### 12.1 不要在训练模型中先手动 Softmax

CrossEntropyLoss 接收 logits，内部使用数值稳定的 log-softmax。训练代码直接传 logits：

```python
loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),  # [B*T,V]
    labels.reshape(-1),              # [B*T]
    ignore_index=-100,
)
```

只有推理采样或展示概率时才显式 Softmax。

### 12.2 Weight Tying 是配置项，不是普遍定律

可让：

$$
W_{vocab}=E
$$

这样输入 Embedding 与输出 LM Head 共享参数，省下 $Vd$ 个参数。但真实模型是否共享必须查看其配置；不能笼统声称所有 GPT/LLaMA 模型都共享。

---

## 13. 第 10 步：交叉熵损失

设 labels 已在 Dataset 中右移：

$$
\mathcal L
=-\frac{1}{N_{valid}}
\sum_{b,t:m_{bt}=1}
\log p_\theta(labels_{bt}\mid input_{b,\le t})
$$

Shape 变化：

$$
logits:[B,T,V]\to[B\cdot T,V]
$$

$$
labels:[B,T]\to[B\cdot T]
$$

### 13.1 单位置直觉

若正确 token 是“爱”，模型给它概率 0.8：

$$
-\log(0.8)\approx0.223
$$

若只给 0.01：

$$
-\log(0.01)\approx4.605
$$

模型越确信错误答案，惩罚越大。

### 13.2 Perplexity

在相同 tokenizer、相同数据和相同 loss 口径下：

$$
PPL=e^{\mathcal L}
$$

如果平均 loss 为 2.3，PPL 约为 9.97。不同 tokenizer 的一个 token 代表的文本长度不同，因此 PPL 不能脱离口径直接横比。

---

## 14. 第 11 步：反向传播到底更新哪些参数

```mermaid
flowchart BT
    L["Cross Entropy Loss"] --> H["LM Head"]
    H --> FN["Final RMSNorm"]
    FN --> B6["Block 6"]
    B6 --> B5["Block 5"]
    B5 --> B4["Block 4"]
    B4 --> B3["Block 3"]
    B3 --> B2["Block 2"]
    B2 --> B1["Block 1"]
    B1 --> E["Token Embedding"]
```

每个 Block 中：

- Attention：$W_Q,W_K,W_V,W_O$；
- SwiGLU：$W_g,W_u,W_d$；
- 两个 RMSNorm 的 $\gamma$；
- 若存在 bias，也会更新 bias。

RoPE 的 cos/sin 是 buffer，不是可学习参数。

### 14.1 LM Head 梯度

把某位置隐藏状态记为 $h\in\mathbb R^d$，logits：

$$
z=hW_{vocab}^\top
$$

Softmax + CE 对 logits 的梯度：

$$
\frac{\partial L}{\partial z}=p-y_{onehot}
$$

因此正确类别的概率会被推高，其他类别被压低。梯度再通过 $W_{vocab}$ 传回隐藏状态，逐层穿过 Block。

### 14.2 残差如何分流梯度

若：

$$
y=x+f(x)
$$

则：

$$
\frac{\partial L}{\partial x}
=\frac{\partial L}{\partial y}
\frac{\partial L}{\partial y}\frac{\partial f}{\partial x}
$$

第一项是不经过复杂子层的直接梯度路径，这正是残差连接有助于深层训练的核心。

---

## 15. 参数量逐项核算

本节假设无 bias、标准 MHA、$d=512,d_{ff}=2048,V=50000,N=6$。

### 15.1 单个 Block

| 组件 | 参数 Shape | 参数量 |
|---|---|---:|
| $W_Q$ | $[512,512]$ | 262,144 |
| $W_K$ | $[512,512]$ | 262,144 |
| $W_V$ | $[512,512]$ | 262,144 |
| $W_O$ | $[512,512]$ | 262,144 |
| $W_g$ | $[2048,512]$ | 1,048,576 |
| $W_u$ | $[2048,512]$ | 1,048,576 |
| $W_d$ | $[512,2048]$ | 1,048,576 |
| RMSNorm $\gamma\times2$ | $2\times[512]$ | 1,024 |
| 合计 | — | **4,195,328** |

> [!note] PyTorch Linear 权重布局
> 数学常写 $xW$，权重为 $[d_{in},d_{out}]$；nn.Linear 内部 weight 存为 $[d_{out},d_{in}]$，前向相当于 $xW^\top+b$。参数量相同，但读代码时要注意布局。

### 15.2 全模型

| 组件 | 参数量 |
|---|---:|
| Embedding | 25,600,000 |
| 6 个 Block | 25,171,968 |
| Final RMSNorm | 512 |
| 独立 LM Head | 25,600,000 |
| 不共享总计 | **76,372,480** |
| 共享 Embedding/LM Head 总计 | **50,772,480** |

约 50.8M 指的是共享权重后的这一具体教学配置。

---

## 16. 训练循环：从 batch 到 AdamW

### 16.1 一次更新

```python
model.train()
optimizer.zero_grad(set_to_none=True)

logits, loss, _ = model(input_ids, labels=labels)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

标准次序：

1. 取 batch；
2. 前向得到 logits；
3. 对有效 labels 计算 loss；
4. 清理旧梯度；
5. backward 累积新梯度；
6. 可选梯度裁剪；
7. optimizer 更新；
8. scheduler 更新；
9. 记录 loss、学习率、grad norm 与 tokens/s。

### 16.2 梯度累积

若单卡 micro-batch 放不下，累积 $A$ 次：

$$
B_{global}=B_{micro}\times A\times world\_size
$$

```python
optimizer.zero_grad(set_to_none=True)
for micro_step, batch in enumerate(micro_batches):
    logits, loss, _ = model(batch["input_ids"], labels=batch["labels"])
    (loss / accum_steps).backward()

torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
scheduler.step()
```

变长序列的严格实现应按有效 token 数加权，而不是永远机械除以固定累积次数。

### 16.3 为什么用 AdamW

AdamW 对一阶、二阶矩做自适应估计，并把 weight decay 与梯度更新解耦。常见但不是唯一选择。训练配置还需要：

- warmup；
- cosine 或其他学习率调度；
- BF16/FP16 混合精度；
- gradient checkpointing；
- 定期 validation；
- model/optimizer/scheduler/RNG checkpoint。

> [!warning] 一定先做“小 batch 过拟合”
> 在大规模训练前，用几十条样本训练到极低 loss。若做不到，先查标签移位、Mask、参数冻结、optimizer、dtype 和数据，不要靠更多 GPU 掩盖实现错误。

---

## 17. 推理不是再跑一次训练

训练输出所有位置的 logits；生成只使用当前最后位置：

$$
logits[:,-1,:]\in\mathbb R^{B\times V}
$$

### 17.1 无缓存的最朴素生成

```text
prompt
→ 完整前向
→ 采样 token 1
→ prompt + token 1 再完整前向
→ 采样 token 2
→ 重复
```

每步重复计算全部历史 token 的 K/V，浪费巨大。

### 17.2 Prefill 与 Decode

```mermaid
flowchart LR
    P["Prompt [B,T]"] --> F["Prefill：并行处理全部 Prompt"]
    F --> C["保存每层 K/V Cache"]
    F --> S1["采样 token 1"]
    S1 --> D["Decode：只输入新 token [B,1]"]
    C --> D
    D --> C2["追加新的 K/V"]
    D --> S2["采样 token 2"]
    S2 --> D
```

- Prefill：处理整段 prompt，关注 TTFT；
- Decode：每次只处理一个新 token，关注每 token 延迟；
- 历史 K/V 复用，历史 Q 不需要缓存，因为未来不会再以历史位置作为新 Query。

### 17.3 KV Cache Shape

标准 MHA 每层：

$$
K_{cache},V_{cache}:[B,H,T_{past},d_h]
$$

所有层的元素数：

$$
2NBHT_{past}d_h
$$

若用 GQA，KV 头数 $H_{kv}<H$：

$$
2NBH_{kv}T_{past}d_h
$$

这就是 GQA 能显著降低 KV Cache 与内存带宽的原因之一。

### 17.4 采样

Temperature：

$$
p_i=\operatorname{softmax}(z_i/\tau)
$$

- $\tau<1$：分布更尖锐；
- $\tau>1$：更多随机性；
- top-k：只保留概率最高的 k 个；
- top-p：保留累计概率达到 p 的最小集合；
- greedy：直接 argmax。

确定性抽取/结构化任务通常降低随机性；创意生成可增加采样多样性。参数选择必须通过任务评估，而不是寻找通用神值。

---

## 18. 训练与推理 Shape 总表

### 18.1 训练

| 阶段 | Shape |
|---|---|
| input_ids | $[B,T]$ |
| labels | $[B,T]$ |
| Embedding | $[B,T,d]$ |
| Q/K/V 线性输出 | 各 $[B,T,d]$ |
| 拆头 | 各 $[B,H,T,d_h]$ |
| Attention scores/weights | $[B,H,T,T]$ |
| Attention context | $[B,H,T,d_h]$ |
| 合并 heads | $[B,T,d]$ |
| SwiGLU gate/up | 各 $[B,T,d_{ff}]$ |
| Block 输出 | $[B,T,d]$ |
| logits | $[B,T,V]$ |
| loss | 标量 |

### 18.2 带缓存推理

| 阶段 | Prefill | 单步 Decode |
|---|---|---|
| 输入 ids | $[B,T_p]$ | $[B,1]$ |
| 新 Q | $[B,H,T_p,d_h]$ | $[B,H,1,d_h]$ |
| Cache K/V | 建立到 $T_p$ | 由 $T_p+t-1$ 增到 $T_p+t$ |
| scores | $[B,H,T_p,T_p]$ | $[B,H,1,T_{all}]$ |
| logits | $[B,T_p,V]$ | $[B,1,V]$ |
| 用于采样 | 最后位置 | 唯一位置 |

---

## 19. 完整可运行 PyTorch 实现

下面实现包含：

- RMSNorm；
- RoPE；
- 标准多头 Causal Attention；
- SwiGLU；
- 6 层 Decoder；
- labels 与 CrossEntropy；
- KV Cache；
- Temperature/top-k 采样。

```python
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50_000
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2_048
    max_seq_len: int = 2_048
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        # x: [..., dim]
        rms_inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * rms_inv).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048, base=10_000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim/2]
        self.register_buffer("cos_cache", angles.cos(), persistent=False)
        self.register_buffer("sin_cache", angles.sin(), persistent=False)

    def forward(self, x, position_ids):
        # x: [B,H,T,Dh], position_ids: [T]
        cos = self.cos_cache[position_ids][None, None, :, :].to(x.dtype)
        sin = self.sin_cache[position_ids][None, None, :, :].to(x.dtype)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.attn_dropout = config.dropout
        self.rope = RotaryEmbedding(self.head_dim, config.max_seq_len)

    def _split_heads(self, x):
        # [B,T,D] -> [B,H,T,Dh]
        B, T, D = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, D = x.shape
        past_len = 0 if past_kv is None else past_kv[0].size(-2)

        q = self._split_heads(self.q_proj(x))
        k_new = self._split_heads(self.k_proj(x))
        v_new = self._split_heads(self.v_proj(x))

        position_ids = torch.arange(
            past_len, past_len + T, device=x.device
        )
        q = self.rope(q, position_ids)
        k_new = self.rope(k_new, position_ids)

        if past_kv is None:
            k, v = k_new, v_new
        else:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k_new), dim=-2)
            v = torch.cat((past_v, v_new), dim=-2)

        # q: [B,H,T,Dh], k/v: [B,H,T_all,Dh]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)

        # 使用绝对位置构造 mask，兼容 Prefill 和有 Cache 的多 token 输入。
        query_pos = torch.arange(past_len, past_len + T, device=x.device)[:, None]
        key_pos = torch.arange(k.size(-2), device=x.device)[None, :]
        allowed = key_pos <= query_pos                    # [T,T_all]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)

        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        weights = F.dropout(
            weights, p=self.attn_dropout, training=self.training
        )
        context = weights @ v                            # [B,H,T,Dh]
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        output = self.o_proj(context)                    # [B,T,D]

        present = (k, v) if use_cache else None
        return output, present


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)
        self.resid_dropout = config.dropout

    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present = self.attn(
            self.attn_norm(x), past_kv=past_kv, use_cache=use_cache
        )
        x = x + F.dropout(attn_out, self.resid_dropout, self.training)
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + F.dropout(ffn_out, self.resid_dropout, self.training)
        return x, present


class MiniDecoderLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids,
        labels=None,
        past_key_values=None,
        use_cache=False,
    ):
        B, T = input_ids.shape
        if past_key_values is None:
            past_key_values = [None] * len(self.blocks)
            past_len = 0
        else:
            past_len = past_key_values[0][0].size(-2)

        assert past_len + T <= self.config.max_seq_len

        x = self.token_embedding(input_ids)               # [B,T,D]
        new_cache = []
        for block, past_kv in zip(self.blocks, past_key_values):
            x, present = block(x, past_kv=past_kv, use_cache=use_cache)
            if use_cache:
                new_cache.append(present)

        x = self.final_norm(x)
        logits = self.lm_head(x)                          # [B,T,V]

        loss = None
        if labels is not None:
            # labels 已与每个 logits 位置对齐，不在这里二次 shift。
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss, (new_cache if use_cache else None)


def sample_next_token(logits, temperature=1.0, top_k=None):
    logits = logits / max(temperature, 1e-5)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        cutoff = torch.topk(logits, k).values[..., -1, None]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def generate(model, prompt_ids, max_new_tokens, eos_id=None,
             temperature=0.8, top_k=50):
    model.eval()
    output_ids = prompt_ids

    # Prefill：一次处理完整 Prompt 并建立 Cache。
    logits, _, cache = model(prompt_ids, use_cache=True)

    for _ in range(max_new_tokens):
        next_id = sample_next_token(
            logits[:, -1, :],
            temperature=temperature,
            top_k=top_k,
        )
        output_ids = torch.cat((output_ids, next_id), dim=1)
        if eos_id is not None and torch.all(next_id.squeeze(-1) == eos_id):
            break

        # Decode：只输入刚生成的一个 token。
        logits, _, cache = model(
            next_id,
            past_key_values=cache,
            use_cache=True,
        )

    return output_ids
```

---

## 20. 三个必须通过的正确性测试

### 20.1 Shape 与有限值

```python
torch.manual_seed(42)
cfg = GPTConfig(
    vocab_size=256,
    d_model=64,
    n_heads=4,
    n_layers=2,
    d_ff=128,
    max_seq_len=32,
)
model = MiniDecoderLM(cfg)

full = torch.randint(0, cfg.vocab_size, (2, 9))
input_ids = full[:, :-1]   # [2,8]
labels = full[:, 1:]       # [2,8]
logits, loss, _ = model(input_ids, labels=labels)

assert logits.shape == (2, 8, 256)
assert loss.ndim == 0
assert torch.isfinite(loss)
```

### 20.2 Causal 防泄漏

复制一条输入，只改变第 5 个 token。第 0～3 位置不允许看到这个变化：

```python
model.eval()
a = torch.tensor([[1, 2, 3, 4, 5, 6]])
b = torch.tensor([[1, 2, 3, 4, 99, 6]])

with torch.inference_mode():
    logits_a, _, _ = model(a)
    logits_b, _, _ = model(b)

torch.testing.assert_close(
    logits_a[:, :4, :],
    logits_b[:, :4, :],
    atol=1e-6,
    rtol=1e-5,
)
```

如果测试失败，优先检查 Mask 方向、query/key 位置和广播。

### 20.3 Cached 与完整前向一致

```python
prefix = torch.tensor([[1, 2, 3, 4]])
new_token = torch.tensor([[5]])

with torch.inference_mode():
    _, _, cache = model(prefix, use_cache=True)
    cached_logits, _, _ = model(
        new_token, past_key_values=cache, use_cache=True
    )

    full_logits, _, _ = model(torch.cat((prefix, new_token), dim=1))

torch.testing.assert_close(
    cached_logits[:, -1, :],
    full_logits[:, -1, :],
    atol=1e-5,
    rtol=1e-4,
)
```

若不一致，常见原因是 RoPE position offset、Cache 拼接维度或 causal mask 的 query 绝对位置错误。

---

## 21. 一次训练到一次生成的最小实验

### 21.1 训练伪代码

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MiniDecoderLM(cfg).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),
    weight_decay=0.1,
)

for step, batch in enumerate(train_loader):
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)

    optimizer.zero_grad(set_to_none=True)
    logits, loss, _ = model(input_ids, labels=labels)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 100 == 0:
        print({
            "step": step,
            "loss": float(loss),
            "grad_norm": float(grad_norm),
        })
```

### 21.2 验证

```python
model.eval()
total_loss = 0.0
total_tokens = 0

with torch.inference_mode():
    for batch in val_loader:
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits, _, _ = model(ids)

        token_loss = F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid = (labels != -100).sum()
        total_loss += float(token_loss)
        total_tokens += int(valid)

val_loss = total_loss / total_tokens
perplexity = math.exp(val_loss)
```

验证用有效 token 总数作为分母，能正确处理不同 batch 的 PAD 数量。

### 21.3 生成

```python
prompt = torch.tensor([[1, 12, 87]], device=device)  # BOS, 我, 爱
generated = generate(
    model,
    prompt,
    max_new_tokens=20,
    eos_id=2,
    temperature=0.8,
    top_k=50,
)
text = tokenizer.decode(generated[0].tolist())
print(text)
```

生成前必须使用与训练相同的 tokenizer、特殊 token 与 chat template。

---

## 22. 从 MHA 扩展到 GQA/MQA

本章先用标准 MHA：

$$
H_q=H_k=H_v=8
$$

GQA 让多个 Query 头共享一组 K/V 头，例如：

$$
H_q=8,\qquad H_{kv}=2
$$

每 4 个 Query 头共享一组 K/V。Shape：

| 张量 | MHA | GQA |
|---|---|---|
| Q | $[B,8,T,64]$ | $[B,8,T,64]$ |
| K/V | $[B,8,T,64]$ | $[B,2,T,64]$ |
| KV Cache | 8 头 | 2 头 |

MQA 是极端情况 $H_{kv}=1$。GQA 的动机、上采样与服务影响见 [[AI-机器学习从0到1/07-序列模型与Transformer/13-GQA MQA与KV Cache|GQA MQA 与 KV Cache]]。

---

## 23. Decoder-only、Encoder-only、Encoder–Decoder

| 架构 | Attention 可见性 | 典型目标 | 输出 |
|---|---|---|---|
| Encoder-only | 双向 | Masked LM、对比学习 | 表示、分类、抽取 |
| Decoder-only | Causal | Next-token | 自回归生成 |
| Encoder–Decoder | Encoder 双向；Decoder 因果 + Cross | 条件生成 | 翻译、摘要等 |

原始 Encoder–Decoder 的 Cross-Attention：

$$
Q=H_{decoder}W_Q
$$

$$
K=H_{encoder}W_K,\qquad V=H_{encoder}W_V
$$

若目标长度 $T_t=6$、源长度 $T_s=10$：

$$
scores:[B,H,6,10]
$$

Decoder 的每个目标位置可以读取全部源序列，但在目标侧仍不能看未来 token。

> [!warning] Encoder–Decoder 并没有“被淘汰”
> Decoder-only 很适合统一开放生成，但 Encoder-only 与 Encoder–Decoder 在检索、分类、翻译、受控生成和特定效率约束下仍有价值。架构选择应由输入输出、训练目标和系统约束决定。

---

## 24. 常见错误：症状、原因、验证

| 症状 | 可能原因 | 最直接验证 |
|---|---|---|
| train loss 异常低，生成很差 | 漏 Causal Mask | 未来 token 改动测试 |
| loss 不下降 | labels 错位/全被忽略 | 解码 input 与 label 对 |
| Attention 输出 NaN | mask/dtype/学习率 | 找首个非有限 scores |
| Cache 推理结果变化 | RoPE offset 错 | cached vs full 测试 |
| 残差相加报错 | $W_O$ 或 $W_d$ 未回到 d | 打印两支 Shape |
| 多头合并报错 | transpose 后直接 view | contiguous + view/reshape |
| PAD 污染 | padding mask/loss mask 错 | 查看 PAD 权重与 labels |
| 推理无法停止 | 未训练/未检查 EOS | 检查 EOS label 和停止逻辑 |
| 显存随生成增长过快 | KV Cache/并发/长度 | 用公式估算并 profile |
| 训练和线上输出不同 | tokenizer/template/eval 不一致 | 固定样例逐层比对 |

---

## 25. 本章知识自检

### 必须能口述

1. 为什么 token id 不能直接当连续数值特征？
2. Q/K/V 分别决定什么？
3. scores 为什么是 $[B,H,T,T]$？
4. 为什么除以 $\sqrt{d_h}$？
5. Causal Mask 在 Softmax 前还是后？
6. RoPE 为什么只作用于 Q/K？
7. $W_O$ 为什么不能省略？
8. Attention 与 FFN 各自负责什么？
9. labels 应如何相对 input_ids 移位？
10. Prefill 与 Decode 的输入 Shape 有何不同？
11. KV Cache 为什么只缓存 K/V？
12. cached 与 uncached 为什么必须数值一致？

### 必须能动手

- [ ] 手算三 token 的 Attention 权重与输出
- [ ] 写出所有层的 Shape
- [ ] 实现 causal leakage test
- [ ] 在一个小 batch 上过拟合
- [ ] 保存并加载 checkpoint
- [ ] 比较有/无 KV Cache 的 logits
- [ ] 实现 greedy、temperature 与 top-k
- [ ] 记录训练 loss、验证 loss、tokens/s 与峰值显存

---

## 26. 进一步阅读

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)：原始 Encoder–Decoder Transformer。
- [RoFormer](https://arxiv.org/abs/2104.09864)：RoPE 的相对位置推导。
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)：RMSNorm。
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：SwiGLU 等 GLU 变体。
- [GQA](https://arxiv.org/abs/2305.13245)：减少 KV 头以改善推理效率。

相关课程：

- [[AI-机器学习从0到1/02-机器学习数学/07-链式法则雅可比与计算图|链式法则、雅可比与计算图]]
- [[AI-机器学习从0到1/04-深度学习基础/04-反向传播逐梯度手算|反向传播逐梯度手算]]
- [[AI-机器学习从0到1/07-序列模型与Transformer/09-位置编码与RoPE|位置编码与 RoPE]]
- [[AI-机器学习从0到1/08-大语言模型训练与应用/05-Decoder-only模型预训练|Decoder-only 模型预训练]]
- [[AI-机器学习从0到1/08-大语言模型训练与应用/17-Prefill Decode KV Cache与推理引擎|Prefill、Decode 与推理引擎]]

> [!success] 学完的判断标准
> 不是“看过 Attention 公式”，而是能从 input_ids 开始，在纸上追踪到 logits 和 loss；能解释训练与 Decode 的不同；能用单元测试证明 Causal Mask 与 KV Cache 正确；能运行最小模型完成训练和生成。
