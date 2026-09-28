---
tags:
  - 深度学习
  - 多模态
  - VLM
  - CLIP
  - LLaVA
  - ViT
  - 对比学习
  - PyTorch
created: 2026-08-26
aliases:
  - VLM完整流程
  - 视觉语言模型
  - Vision-Language Model
  - 多模态模型
  - CLIP
  - LLaVA
---

# VLM 视觉语言模型完整流程详解：让机器狗看懂场景、听懂指令

> [!abstract] 概述
> 本文是"其他应用"系列的第四篇。前三篇讲了**生成**（[[2D扩散模型-DDPM完整流程详解]]、[[Stable Diffusion与条件生成完整流程详解]]）和**重建**（[[3DGS完整流程详解]]）；本文讲**理解**——让机器同时看懂画面、读懂文字。
>
> 全程围绕同一故事的第四季：**机器狗 4.0——看懂场景的机器狗**。前几季的机器狗要么靠人工编号格子、要么靠传感器向量；现在它装上了摄像头，需要回答"充电桩在哪？""前方有障碍物吗？"这类**视觉问答**。完整拆解：VLM 是什么、CLIP 怎么把图和文对齐到同一空间（对比学习手工验算）、LLaVA 怎么把视觉特征注入大语言模型（生成式 VLM）、训练的两阶段（预训练对齐 → 指令微调）、完整推理流程与维度变化、以及它如何成为 VLA（视觉-语言-动作模型）的"大脑"。
>
> **一句话总结**：VLM = 给大语言模型装上一双眼睛——CLIP 先学会"图和文说同一件事"（对齐到公共空间），LLaVA 再把图像特征当成"外语单词"喂给 LLM，LLM 用自己已有的语言能力"翻译"出对画面的理解。

---

## 问题设定：机器狗 4.0——看懂场景

### 前几季回顾与新需求

| 季 | 机器狗怎么"看"世界 | 局限 |
|----|-------------------|------|
| 1（[[Q-Learning完整流程详解]]） | 格子编号（人工离散化） | 换个房间就作废 |
| 2（[[DQN完整流程详解]]） | 传感器向量 `[x, y, h]` 或像素 | 理解画面但不理解语言 |
| 3（[[策略梯度与PPO完整流程详解]]） | 连续传感器 `[d, φ]` | 同上，且不能接受自然语言指令 |
| 4（本文） | **摄像头画面 + 语言指令** | 需要"看懂"+"听懂"→ 才能"做对" |

### 新需求：视觉问答（VQA）

机器狗的摄像头拍到一帧画面，人用自然语言提问：

```text
画面：房间里有红色充电桩（右前方）、蓝色箱子（左前方）、一堵墙（正前方）
提问："充电桩在哪？"
期望回答："右前方，约 2 米处。"
```

这不是简单的图像分类（输出一个标签），而是**理解画面内容 + 理解语言问题 → 生成自然语言回答**。

### 为什么不能分开做（先视觉再语言）

| 方案 | 问题 |
|------|------|
| 先用图像分类输出"红色物体"，再拼文字 | 分类器不知道"红色物体 = 充电桩"；丢失了语义关联 |
| 纯语言模型 | 没看过画面，只能瞎编 |
| **VLM** | 图像特征和语言特征在同一个空间里**直接比较**——"看到红"和"读到红"指向同一个向量 |

> [!example] 类比：双语翻译官
> 一个只懂中文的人看图、一个只懂英文的人读描述，两人没法交流。VLM 就是给两人各发一本**"图-文对照词典"**：图里的"红色"和文字里的"red"指向词典里同一个条目。有了这本词典，看图的人能找到"红"在词典里的位置，读文字的人也能——位置近就是"说的是同一件事"。

---

## VLM 的两大流派

```mermaid
flowchart TD
    ROOT["VLM 视觉语言模型"] --> CL["对比型<br/>(Contrastive)"]
    ROOT --> GEN["生成型<br/>(Generative)"]

    CL --> CL1["CLIP (2021)<br/>图编码器 + 文编码器<br/>对比学习对齐"]
    CL1 --> CL2["输出: 相似度分数<br/>用途: 检索、分类、零样本"]
    CL2 --> CL3["✓ 训练简单稳定<br/>✗ 不能自由生成文本"]

    GEN --> GEN1["LLaVA / Qwen-VL<br/>图编码器 + LLM<br/>视觉特征注入语言模型"]
    GEN1 --> GEN2["输出: 自由文本<br/>用途: VQA、描述、对话"]
    GEN2 --> GEN3["✓ 能生成任意回答<br/>✗ 训练更复杂、更耗资源"]

    style CL fill:#e1f5fe
    style GEN fill:#e8f5e9
```

| | 对比型（CLIP） | 生成型（LLaVA） |
|---|---------------|----------------|
| 能否生成文本 | 不能，只给相似度 | **能**，自由生成 |
| 训练数据 | 亿级图-文对 | 先用 CLIP 对齐，再指令微调 |
| 输出 | 标量相似度 | token 序列 |
| 典型用途 | 检索、零样本分类 | VQA、图像描述、对话 |
| 本文角色 | **第 2-3 节**（对齐地基） | **第 4-5 节**（生成主力） |

> [!important] 两者的关系
> LLaVA 的视觉编码器**就是 CLIP 的图像编码器**——先用 CLIP 把图像变成"语言模型能消化的特征"，再交给 LLM 生成文本。所以理解 CLIP 是理解 LLaVA 的前置。

---

## 流程总览

```mermaid
flowchart TD
    subgraph CLIP_TRAIN["阶段一: CLIP 对齐预训练"]
        direction TB
        A1["图像 → ViT 编码器<br/>→ 图像特征 I [1, 512]"] --> A2
        A2["图像特征 I<br/>[B, 512]"] --> A3["对比损失<br/>最大化对角线 / 最小化非对角"]
        T1["文本 → Transformer 编码器<br/>→ 文本特征 T [1, 512]"] --> T2
        T2["文本特征 T<br/>[B, 512]"] --> A3
    end

    CLIP_TRAIN --> FREEZE["冻结 ViT<br/>(视觉特征已够好)"]

    subgraph LLaVA_TRAIN["阶段二: LLaVA 指令微调"]
        direction TB
        B1["图像 → 冻结的 ViT<br/>→ 视觉特征 [N, D]"] --> B2["MLP 投影<br/>[N, D] → [N, L]"]
        B2 --> B3["视觉 token 序列<br/>与文本 token 拼接"]
        Q1["指令文本<br/>'充电桩在哪？'"] --> T3["Tokenizer<br/>→ 文本 token"]
        T3 --> B3
        B3 --> B4["LLM (如 LLaMA)<br/>自回归生成回答"]
        B4 --> B5["损失: 只对回答部分算 CE<br/>(图像和指令部分不算)"]
    end

    LLaVA_TRAIN --> USE["使用: 图 + 问题 → 回答"]

    style CLIP_TRAIN fill:#e1f5fe
    style LLaVA_TRAIN fill:#e8f5e9
    style USE fill:#c8e6c9
```

**与 Stable Diffusion 的关系**：Stable Diffusion 里 CLIP 把文本编码后通过 Cross-Attention 注入 U-Net（见 [[Stable Diffusion与条件生成完整流程详解]] 第 2-3 节）。本文的 CLIP 做的是同一件事——把文本变成向量——只不过下游不是"画图"而是"回答问题"。

---

## 第 1 步：图像编码器——ViT 把画面变成 token

### 1.1 ViT 结构回顾

ViT（Vision Transformer）把一幅图像当作一个"词序列"处理（原理详见 [[Transformer完整流程详解]]）：

```text
图像 [3, 224, 224]
    │ 切成 14×14 = 196 个 patch，每块 16×16 像素
    ▼
每个 patch 展平 [768] → Linear 投影 → 196 个视觉 token [196, 768]
    + 1 个 [CLS] token 拼在前面 → [197, 768]
    + 位置编码（告诉模型每个 patch 在画面哪里）
    ▼
Transformer Encoder × L 层
    ▼
输出 [197, 768]
    [CLS] 位置的输出 = 整幅图的摘要特征 I ∈ R^768
```

> [!note] 为什么用 ViT 不用 CNN？
> CLIP 时代（2021）ViT 和 CNN 都有人试，最终 ViT 胜出——因为 CLIP 的文本端是 Transformer，视觉端也用 Transformer 可以共享设计经验，且大规模数据下 ViT 的全局注意力比 CNN 的局部感受野更有优势。CNN 版本叫 ResNet-CLIP，效果略逊。CNN 原理见 [[CNN完整流程详解]]。

### 1.2 Patch 切分的手工验算

| 步骤 | 计算 | 结果 |
|------|------|------|
| 输入图像 | $3 \times 224 \times 224$ | 150,528 个像素值 |
| Patch 大小 | $16 \times 16$ | 每 patch 256 像素 |
| Patch 数量 | $(224/16) \times (224/16) = 14 \times 14$ | **196 个** |
| 每 patch 展平 | $3 \times 16 \times 16 = 768$ | 与 ViT 的 $d_{model}=768$ 对齐 |
| 加 [CLS] | $196 + 1$ | **197 个 token** |

### 1.3 CLIP 用的 ViT 参数量

| 组件 | 参数量 |
|------|--------|
| Patch 投影 $768 \times 768 + 768$ | 590,592 |
| 位置编码 $197 \times 768$ | 151,296 |
| Transformer 层 $\times$ 12 | $12 \times 7,087,872$ | 85,054,464 |
| **合计** | **≈ 8,600 万** |

> [!note] CLIP 的图像和文本编码器各约 8,600 万参数，加起来约 1.7 亿——比 LLM 小得多，但训练用了 4 亿图文对。

---

## 第 2 步：文本编码器——把指令变成向量

### 2.1 结构

CLIP 的文本编码器也是一个 Transformer（Decoder-only，见 [[Transformer完整流程详解]]、[[Encoder-Decoder Transformer完整流程详解]]）：

```text
"充电桩在哪？" → Tokenizer → [BOS, 充, 电, 桩, 在, 哪, ?, EOS]
    + 位置编码
    ▼
Transformer Encoder × 12 层
    ▼
取 [EOS] 位置的输出 = 整句的摘要特征 T ∈ R^512
```

> [!note] 为什么取 [EOS] 而不是 [CLS]？
> CLIP 的文本端实验发现 [EOS] token 的输出比 [CLS] 效果更好（与 ViT 端取 [CLS] 不同，这是经验选择）。

### 2.2 关键设计：两个编码器输出维度必须相同

| 编码器 | 输出维度 | 为什么 |
|--------|---------|--------|
| ViT 图像编码器 | $I \in \mathbb{R}^{d}$ | 要在同一空间比较 |
| 文本编码器 | $T \in \mathbb{R}^{d}$ | 维度不同没法算距离 |

CLIP-BASE 取 $d = 512$（ViT 内部 $d_{model}=768$，最后加一层投影 $768 \to 512$）。

---

## 第 3 步：对比学习——让图和文说同一种语言

### 3.1 核心思想

一个 batch 里 $B$ 张图、$B$ 句文，理想情况下第 $i$ 张图应该和第 $i$ 句文匹配（对角线），和不匹配的（非对角线）拉开距离。

```text
         文本0  文本1  文本2  文本3
图像0  [ 0.95   0.02   0.01   0.02 ]   ← 图0 应该和 文0 最像
图像1  [ 0.01   0.97   0.01   0.01 ]   ← 图1 应该和 文1 最像
图像2  [ 0.02   0.01   0.96   0.01 ]
图像3  [ 0.01   0.02   0.02   0.95 ]
```

### 3.2 InfoNCE 损失（手工验算）

$$
\text{sim}(I_i, T_j) = \frac{I_i \cdot T_j}{\|I_i\| \|T_j\|} \quad\text{（余弦相似度）}
$$

$$
\mathcal{L}_{\text{image}\to\text{text}} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(\text{sim}(I_i, T_i) / \tau)}{\sum_{j=1}^{B} \exp(\text{sim}(I_i, T_j) / \tau)}
$$

**数值例子**（$B=4$，$\tau = 0.07$）：

| 图-文对 | 余弦相似度 | $\exp(\text{sim}/\tau)$ |
|---------|-----------|------------------------|
| 图0-文0（正样本） | 0.95 | $\exp(0.95/0.07) = \exp(13.57)$ |
| 图0-文1（负样本） | 0.20 | $\exp(0.20/0.07) = \exp(2.86)$ |
| 图0-文2（负样本） | 0.10 | $\exp(0.10/0.07) = \exp(1.43)$ |
| 图0-文3（负样本） | 0.15 | $\exp(0.15/0.07) = \exp(2.14)$ |

分母 = $\exp(13.57) + \exp(2.86) + \exp(1.43) + \exp(2.14) \approx \exp(13.57) \times (1 + 0.001 + 0.0003 + 0.0007)$

$$
\mathcal{L}_{\text{图0}} = -\log\frac{\exp(13.57)}{\text{分母}} \approx -\log(0.999) \approx 0.001
$$

> [!important] 温度参数 τ 的作用
> $\tau$ 控制分布的"锐度"。$\tau$ 小 → 指数被放大，正负样本差距拉大，模型更"挑剔"；$\tau$ 大 → 分布平坦，区分度低。CLIP 用 $\tau = 0.07$（可学习，初始化为此值），比一般对比学习的 $\tau = 0.5$ 小得多——这是 4 亿数据量撑得起的小温度。
>
> （类比：图像识别中 softmax 温度 = 置信度校准温度。温度低 = 模型笃定；温度高 = 模型犹豫。）

### 3.3 对称损失

CLIP 同时算"图→文"和"文→图"两个方向的损失，取平均：

$$
\mathcal{L} = \frac{1}{2}(\mathcal{L}_{\text{image}\to\text{text}} + \mathcal{L}_{\text{text}\to\text{image}})
$$

双向都做 = 既让图像学会找文本，也让文本学会找图像。

### 3.4 训练代码骨架

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIP(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.image_encoder = ViT(d_model=768, n_layers=12)   # 输出 [B, 768]
        self.text_encoder  = TextTransformer(d_model=512, n_layers=12)
        self.image_proj = nn.Linear(768, d)   # 768 → 512
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1/0.07))

    def forward(self, images, texts):
        I = self.image_proj(self.image_encoder(images))  # [B, 512]
        T = self.text_encoder(texts)                     # [B, 512]
        I = F.normalize(I, dim=-1)                       # L2 归一化
        T = F.normalize(T, dim=-1)

        logits = self.logit_scale.exp() * I @ T.T        # [B, B] 相似度矩阵
        labels = torch.arange(B)                          # 对角线是正样本
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        return (loss_i2t + loss_t2i) / 2
```

---

## 第 4 步：从 CLIP 到 LLaVA——把视觉特征喂给 LLM

### 4.1 CLIP 的局限

CLIP 只能算相似度，不能生成文本。机器狗需要的不只是"这幅图和'充电桩'相似度高"，而是"充电桩在右前方约 2 米处"这样的**自然语言回答**。

### 4.2 LLaVA 的思路：视觉特征 = "外语单词"

```text
图像 → 冻结的 CLIP ViT → 196 个视觉特征 [196, 768]
    → MLP 投影 [196, 768] → [196, 4096]   (投影到 LLM 的词嵌入维度)
    → 当作 196 个"视觉 token"和文本 token 拼在一起
    → LLM (LLaMA) 自回归生成回答
```

> [!example] 类比：给文盲配翻译
> LLM 是个博览群书的"文盲翻译官"——什么都知道，但只懂文字，看不懂图。LLaVA 的做法：让 CLIP 当"视力翻译员"，把画面翻译成 196 个"视觉单词"，塞到翻译官的书桌上。翻译官看到这些视觉单词（位置、颜色、物体特征已经编码在里面），结合语言指令，用自己已有的语言能力写出回答。
>
> （图像识别类比：ViT 像特征提取的 CNN backbone，LLaVA 的投影层像把 backbone 输出适配到下游任务头——只不过这里的"任务头"是一个完整的 LLM。）

### 4.3 投影层的作用

| 层 | 输入 | 输出 | 参数量 |
|----|------|------|--------|
| CLIP ViT（冻结） | `[3, 224, 224]` | `[197, 768]` | 8,600 万（不更新） |
| MLP 投影 | `[197, 768]` | `[197, 4096]` | $768 \times 4096 + 4096 \times 4096 \approx$ **1,900 万** |
| LLM（如 LLaMA-7B） | `[197+N_text, 4096]` | `[197+N_text, 4096]` | **70 亿**（微调时更新） |

> [!note] 阶段二只训练什么？
> 阶段二冻结 CLIP ViT（视觉编码已经够好），只训练 MLP 投影层和 LLM（或只训练 MLP，LLM 用 LoRA 微调）。这是"站在 CLIP 肩膀上"的效率优势——不用从头学视觉。

### 4.4 Token 拼接的维度验算

输入：一张图 + 指令"充电桩在哪？" + 回答"右前方约2米处"

| 段 | Token 数 | 内容 |
|----|---------|------|
| 视觉 token | 197 | CLIP ViT 输出投影后 |
| 指令 token | ~6 | "充电桩在哪？" |
| 回答 token | ~8 | "右前方约2米处" |
| 总序列 | ~211 | 拼成一条喂给 LLM |

```text
[VIS] [VIS] ... [VIS] [BOS] 充 电 桩 在 哪 ？ [右] [前] [方] [约] [2] [米] [处] [EOS]
└── 197 个视觉 token ──┘  └── 指令(不算 loss) ──┘  └── 回答(只这里算 loss) ──┘
```

---

## 第 5 步：训练全流程

### 阶段一：CLIP 对齐预训练

| 项 | 值 |
|----|-----|
| 数据 | 4 亿图文对（WIT 数据集） |
| 图像编码器 | ViT-B/16（8,600 万参数） |
| 文本编码器 | Transformer 12 层（6,300 万参数） |
| 损失 | 对称 InfoNCE |
| Batch size | 32,768（超大 batch 保证负样本多样性） |
| 训练步数 | ~12 天，256 个 V100 |
| 产物 | 两个编码器权重，图像和文本在同一空间 |

### 阶段二：LLaVA 指令微调

| 项 | 值 |
|----|-----|
| 数据 | 15 万条图像-指令-回答三元组（GPT-4 生成） |
| 冻结 | CLIP ViT |
| 可训练 | MLP 投影 + LLM（或 LoRA） |
| 损失 | 交叉熵（只对回答部分，见 [[任务与函数选型指南]]） |
| Batch size | 32 |
| 训练时间 | 8 × A100，约 1 天 |

### 损失函数：自回归交叉熵

$$
\mathcal{L} = -\sum_{t \in \text{回答部分}} \log P_\theta(\text{token}_t \mid \text{视觉 token}, \text{指令 token}, \text{token}_{<t})
$$

> [!note] 为什么视觉和指令部分不算 loss？
> 模型看到的是"图像+指令"，要学的是"给定图像和指令，怎么回答"。图像和指令是输入条件，不是要预测的目标——和 [[Transformer完整流程详解]] 里 GPT 训练时只对回答部分算 loss 同理。

### 训练代码骨架（阶段二）

```python
class LLaVA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = CLIPVisionModel.from_pretrained(...)   # 冻结
        self.mlp = nn.Sequential(nn.Linear(768, 4096), nn.GELU(),
                                 nn.Linear(4096, 4096))              # 可训练
        self.llm = LlamaForCausalLM.from_pretrained(...)             # LoRA 微调

    def forward(self, images, input_ids, labels):
        with torch.no_grad():
            vis_feat = self.vision_encoder(images).last_hidden_state  # [B, 197, 768]
        vis_embeds = self.mlp(vis_feat)                               # [B, 197, 4096]
        txt_embeds = self.llm.model.embed_tokens(input_ids)           # [B, N_txt, 4096]
        inputs_embeds = torch.cat([vis_embeds, txt_embeds], dim=1)   # [B, 197+N, 4096]

        # labels: 视觉和指令位置 = -100(忽略), 只在回答位置有真实 token
        outputs = self.llm(inputs_embeds=inputs_embeds, labels=labels)
        return outputs.loss
```

---

## 第 6 步：使用（推理流程）

### 6.1 零样本分类（CLIP 的经典用法）

不用训练新分类器，直接用自然语言做"零样本"：

```python
# "这是猫还是狗？" → 不用训练分类器，直接问 CLIP
classes = ["一张猫的照片", "一张狗的照片"]
text_feats = clip_encode_text(classes)          # [2, 512]
image_feat = clip_encode_image(dog_image)       # [1, 512]
sims = image_feat @ text_feats.T                # [1, 2]
# [0.3, 0.8] → 预测：狗
```

> [!example] 类比：考试不背题，看题干找最像的
> 传统分类器要训几千张猫狗照片才能分；CLIP 像个"没上过这堂课但读过百科全书"的学生——给它"一张猫的照片"和"一张狗的照片"两段描述，再给它看图，它选描述和图最像的那个。这就是**零样本**的威力。

### 6.2 视觉问答（LLaVA 的用法）

```python
# 机器狗拍照 + 提问 → 回答
image = capture_camera()                         # [3, 224, 224]
question = "充电桩在哪里？"
prompt = f"Question: {question} Answer:"
answer = llava_generate(image, prompt)
# → "右前方约2米处。"
```

### 6.3 推理时维度变化总表

| 阶段 | 形状 | 说明 |
|------|------|------|
| 输入图像 | `[3, 224, 224]` | RGB 画面 |
| ViT patch | `[196, 768]` | 14×14 切块 |
| +[CLS] | `[197, 768]` | 拼摘要 token |
| ViT 输出 | `[197, 768]` | 经 12 层 Transformer |
| CLIP 投影 | `[197, 512]` | → 公共空间（CLIP 推理到此为止） |
| LLaVA MLP 投影 | `[197, 4096]` | → LLM 词嵌入维度 |
| 拼接指令 token | `[197+N, 4096]` | 视觉 + 语言 |
| LLM 生成 | 逐 token | 自回归解码 |
| 输出文本 | "右前方约2米处。" | 自然语言 |

---

## 第 7 步：VLM 如何成为 VLA 的"大脑"

VLM 解决了"看懂 + 听懂"，但机器狗最终要**做动作**。把 VLM 的输出从"文字回答"换成"动作指令"，就得到了 VLA（Vision-Language-Action）：

| | VLM（本文） | VLA（下一篇） |
|---|------------|--------------|
| 输入 | 图像 + 语言 | 图像 + 语言 |
| 输出 | 文字回答 | **机器人动作** |
| 典型模型 | LLaVA、Qwen-VL | RT-2、OpenVLA、π0 |
| 下一篇 | → | [[VLA视觉语言动作模型完整流程详解]] |

> [!important] VLM 是 VLA 的前置
> VLA 的视觉编码器和语言理解完全继承自 VLM——先学会看懂和听懂，再学怎么动。所以理解本文是理解 VLA 的前置条件。

---

## 超参数速查

| 参数 | CLIP-BASE 值 | LLaVA-1.5 值 |
|------|-------------|-------------|
| 图像尺寸 | 224×224 | 336×336 |
| Patch 大小 | 16×16 | 14×14 |
| 视觉 token 数 | 197 | 577（336/14=24→576+1） |
| 公共空间维度 $d$ | 512 | — |
| LLM 维度 | — | 4,096 |
| 对比温度 $\tau$ | 0.07（可学习） | — |
| 预训练数据 | 4 亿图文对 | 5.5 亿（CLIP 预训练） |
| 指令微调数据 | — | 15 万条 |
| 总参数 | ~1.5 亿 | ~70 亿（LLM 占绝大部分） |

---

## 常见陷阱

| 陷阱 | 症状 | 原因 | 解决 |
|------|------|------|------|
| 对比学习 batch 太小 | 正负样本区分不开 | 负样本不够多样 | 用大 batch（CLIP 用 32K）或 MoCo 队列 |
| 图像和文本维度不一致 | 相似度算不了 | 漏了投影层 | 加 Linear 把两路投影到同维度 |
| 指令部分也算了 loss | 模型学会"背指令" | labels 没设 -100 | 只在回答 token 上设真实标签 |
| 零样本分类提示太简单 | "猫"和"狗"效果差 | 缺少上下文 | 用 "a photo of a {class}" 模板 |
| 视觉 token 太多 | LLM 上下文不够用 | 高分辨率图 patch 爆炸 | 用 Q-Former 压缩（BLIP-2）或降分辨率 |
| ViT 没冻结直接训 | 显存爆炸 | 白白更新 8,600 万参数 | 阶段二冻结 ViT，只训投影+LLM |
| 回答是瞎编的 | 画面没有的东西也说得头头是道 | LLM 幻觉 | 加视觉 grounding 辅助任务或 RLHF 校准 |
| 图像没归一化 | 收敛极慢 | 像素值 [0,255] 入网 | 用 CLIP 的 mean/std 归一化 |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| VLM | 视觉语言模型，同时理解图像和文本 |
| ViT | 把图像切成 patch 当 token 序列，用 Transformer 编码 |
| CLIP | 对比型 VLM：图和文投影到同一空间，靠相似度匹配 |
| InfoNCE | 对比损失：拉近正样本、推远负样本 |
| 温度 τ | 控制相似度分布锐度，越小越"挑剔" |
| 零样本 | 不训练新分类器，靠自然语言描述直接分类 |
| LLaVA | 生成型 VLM：CLIP ViT + MLP 投影 + LLM |
| 视觉 token | CLIP ViT 输出投影到 LLM 维度后的特征序列 |
| 指令微调 | 用图像-指令-回答三元组微调，学会遵循指令回答 |
| 对称损失 | 同时做图→文和文→图的对比 |
| Q-Former | BLIP-2 的视觉 token 压缩器（196→32） |

---

## 相关笔记

- [[Transformer完整流程详解]] — ViT 和文本编码器的底层架构
- [[Encoder-Decoder Transformer完整流程详解]] — Cross-Attention 在 VLM 中的变体应用
- [[CNN完整流程详解]] — ViT 之前的图像编码器路线
- [[Stable Diffusion与条件生成完整流程详解]] — CLIP 文本编码器的另一个下游（注入 U-Net）
- [[2D扩散模型-DDPM完整流程详解]] — 扩散模型的视觉生成路线
- [[3DGS完整流程详解]] — 3D 场景重建，可为 VLM 提供场景输入
- [[反向传播详解]] — 对比损失和交叉熵的梯度链路
- [[任务与函数选型指南]] — 交叉熵（文本生成）与对比损失的对齐
- [[RLHF与大模型对齐]] — VLM 的 LLM 部分也可用 RLHF 对齐
- [[策略梯度与PPO完整流程详解]] — VLA 中动作生成的策略梯度路线
- [[VLA视觉语言动作模型完整流程详解]] — 直接续篇：从"看懂+听懂"到"做对"
