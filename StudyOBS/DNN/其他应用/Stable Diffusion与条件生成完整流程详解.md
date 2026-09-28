---
tags:
  - 深度学习
  - 扩散模型
  - Stable Diffusion
  - LDM
  - DiT
  - 文生图
  - CLIP
created: 2026-08-21
aliases:
  - Stable Diffusion
  - SD完整流程
  - 潜空间扩散
  - LDM
  - 文生图完整流程
---

# Stable Diffusion 与条件生成完整流程详解

> [!abstract] 概述
> 本文对照 [[2D扩散模型-DDPM完整流程详解]]，讲清 **Stable Diffusion（潜空间扩散模型 LDM）** 在 DDPM 之上的两大升级：**① 把扩散搬到压缩潜空间**（VAE），**② 把文字条件注入去噪网络**（Cross-Attention + CFG）。以"一只戴头盔的机器狗，赛博朋克风格"为输入提示词，配合完整推理伪代码和逐组件维度变化，走完从提示词到 512×512 成图的全部流程。
>
> **一句话总结**：Stable Diffusion = 先在一张 64×64 的"小草稿纸"上反复打草稿（潜空间去噪），画好后交给"放大师"（VAE 解码器）输出高清大图；文字提示词是甲方需求单，通过 Cross-Attention 每一步都递到画师眼前。

---

## 流程总览

```mermaid
flowchart TD
    subgraph INFERENCE["推理（文生图）完整链路"]
        P["提示词 Prompt<br/>'a robot dog, cyberpunk'"] --> TE["CLIP 文本编码器<br/>[77, 768]"]
        R["随机噪声 x_T ~ N(0,I)<br/>[1, 4, 64, 64]"] --> DN
        TE --> DN
        subgraph DN["去噪循环 × 20~50 步"]
            U["U-Net / DiT 去噪网络<br/>输入: x_t + t + 文本嵌入<br/>输出: 预测噪声 [1, 4, 64, 64]"]
            U --> CFG["CFG 引导合成<br/>ε = ε_u + w·(ε_c − ε_u)"]
            CFG --> UP["更新 x_t → x_(t−1)"]
            UP --> U
        end
        UP --> DEC["VAE 解码器<br/>[1, 4, 64, 64] → [1, 3, 512, 512]"]
        DEC --> IMG["最终图像"]
    end

    subgraph TRAIN["训练阶段（预训练各组件）"]
        V1["VAE 训练<br/>重构 + KL 损失"] --> V2["冻结"]
        D1["去噪网络训练<br/>在潜空间重复 DDPM 流程<br/>+ 文本条件 + 10% 随机丢条件"]
    end

    style INFERENCE fill:#e1f5fe
    style TRAIN fill:#f3e5f5
    style DN fill:#e8f5e9
    style IMG fill:#c8e6c9
```

> [!note] SD 的三件套缺一不可
> **VAE**（负责压缩/还原）、**文本编码器**（负责理解提示词）、**去噪网络**（负责真正的"画画"）。三个组件分开训练：VAE 和文本编码器通常冻结，只有去噪网络在扩散训练中更新。

---

## 1. 为什么要搬进潜空间

直接在 512×512 像素上做 DDPM，每一步 U-Net 都要处理 786,432 维输入，自注意力计算量随分辨率平方增长。Stable Diffusion（论文原名 *Latent Diffusion Models*）的做法：

| | 像素空间（DDPM） | 潜空间（SD） |
|---|---|---|
| 扩散发生的位置 | `[3, 512, 512]` | `[4, 64, 64]` |
| 数据维度 | 786,432 | 16,384（**压缩 48 倍**） |
| 每步计算量 | 巨大 | 小 |
| 生成质量 | — | 几乎无损（VAE 重构质量足够好） |

> [!example] 类比：草稿纸与放大师
> 让画师直接在 4 米长的巨墙上作画，每一笔成本都很高。SD 的办法：画师先在 A6 小卡片上打草稿（VAE 编码器已经证明"卡片上的内容"足以还原大图），草稿定稿后，交给**放大师**（VAE 解码器）按草稿把大图精确放大。作画的所有反复修改都发生在小卡片上，放大只做一次。

### VAE 的两个部分

```python
# 8 倍空间下采样，通道 3 → 4（潜空间"通道"不是 RGB，是学出来的特征通道）
z = vae_encoder(image)      # [B, 3, 512, 512] → [B, 4, 64, 64]   压缩
x_hat = vae_decoder(z)      # [B, 4, 64, 64]  → [B, 3, 512, 512]  还原
```

- **训练损失**：重构损失（L1/L2）+ KL 正则（让潜空间分布接近标准高斯，采样时才能直接 `randn`）
- VAE 训练好后**冻结**，扩散全程只在 $z$ 空间进行，解码只在最后调用一次

---

## 2. 文本编码器：把提示词变成数字

### 2.1 CLIP 文本塔

Stable Diffusion 1.x/2.x 使用 CLIP 的文本编码器（SD3/FLUX 换成更大的 T5 + CLIP 组合，思路一致）：

```python
tokens = tokenizer(prompt)               # 词元化，最长 77 个 token
text_emb = clip_text_encoder(tokens)     # [77, 768]
```

| 项目 | 值 | 说明 |
|---|---|---|
| 最大 token 数 | 77 | CLIP 训练时的截断长度，不足补 padding，超了截断 |
| 嵌入维度 | 768 | 每个 token 一个 768 维向量 |
| 架构 | Transformer Encoder | 见 [[Transformer完整流程详解]]，与 [[BERT vs GPT]] 中的 BERT 同族 |
| 训练目标 | 图文对比学习 | 让"图片"和"描述它的文字"在嵌入空间里靠近 |

> [!note] 为什么提示词太长会被截断？
> 77 是 CLIP 预训练时定死的序列长度。这就是为什么社区总结出"关键词堆叠式提示词"（`masterpiece, best quality, robot dog`）——在有限 token 里塞进高信息密度的词。

### 2.2 负面提示词（Negative Prompt）

除了正向提示词，还可以给一条**负面提示词**（如 `blurry, low quality, extra legs`）。它同样过 CLIP 编码，在 CFG 环节扮演"反方向"角色（见第 4 节），相当于给画师一张"雷区清单"。

---

## 3. 条件注入：Cross-Attention

DDPM 的 U-Net 只看 $(x_t, t)$；SD 的 U-Net 还要看文本。注入方式是在 U-Net 的每一层插一个 **Cross-Attention 模块**（数学细节见 [[Self-Attention数学推导]]）：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V
\]

关键区别：**Q 来自图像特征，K/V 来自文本嵌入**——

```python
Q = W_q(image_features)   # [B, H*W, d]   图像特征发起"提问"
K = W_k(text_emb)         # [B, 77, d]     文本提供"索引"
V = W_v(text_emb)         # [B, 77, d]     文本提供"内容"
attn_out = softmax(Q @ K.T / sqrt(d)) @ V   # [B, H*W, d]
```

> [!example] 类比：画师边画边查需求单
> 去噪网络的每一层都像一个画师工作组：画到某个区域（图像特征做 Q），就去查一遍需求单（文本做 K/V）——"这个位置该画什么？"需求单上"helmet"这个词和当前画布的"头部区域"匹配度高（attention 权重大），就往那里画头盔。**画布每变一步，就重新查一遍需求单**，这就是"每步去噪都被条件控制"的含义。

---

## 4. Classifier-Free Guidance：让画师"听话"

### 4.1 训练时埋的伏笔

训练去噪网络时，**随机 10% 丢掉文本条件**（换成空串），让同一个网络学会两种模式：

- $\varepsilon_\theta(x_t, t, \text{text})$：条件模式（听需求单）
- $\varepsilon_\theta(x_t, t, \varnothing)$：无条件模式（自由发挥）

### 4.2 推理时的引导公式

$$
\varepsilon = \underbrace{\varepsilon_{\text{uncond}}}_{\text{自由发挥}} + w \cdot \left(\underbrace{\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}}}_{\text{需求单带来的方向}}\right),\quad w \approx 7.5
$$

每个去噪步要跑**两次** U-Net（条件 + 无条件），再把差值放大 $w$ 倍叠加回去。

| CFG 强度 $w$ | 效果 |
|---|---|
| 1 | 完全不加引导，画面有创意但常跑题 |
| 7~9 | 甜点区：既贴合提示词又自然（SD 默认 7.5） |
| 15+ | 过度引导：颜色过饱和、构图僵硬、肢体崩坏 |

> [!example] 类比：两个版本的对比放大
> 画师先交两版草稿——"完全按需求单画的"和"完全自由发挥的"。你把两版的**差异**找出来，告诉画师："这个方向是对的，往这边再走 7.5 倍！"引导越强越贴合需求，但逼太狠（$w$ 过大）画师就开始应付了事，画得又艳又假。

---

## 5. 完整推理流程（含维度）

```python
@torch.no_grad()
def stable_diffusion(prompt, negative_prompt, steps=30, cfg=7.5):
    # ① 文本编码（一次）
    cond = clip_encode(prompt)                # [1, 77, 768]
    uncond = clip_encode(negative_prompt)     # [1, 77, 768]
    text_batch = torch.cat([uncond, cond])    # [2, 77, 768]

    # ② 潜空间初始噪声（一次）
    x_t = torch.randn(1, 4, 64, 64)           # [1, 4, 64, 64]

    # ③ 去噪循环（steps 次，DDIM/Euler 跳步采样）
    timesteps = schedule(1000, steps)          # 如 [999, 965, …, 0] 共 30 个
    for t in timesteps:
        x_in = torch.cat([x_t, x_t])           # [2, 4, 64, 64]  无条件+条件两份
        t_in = torch.cat([t, t])               # [2]
        eps = unet(x_in, t_in, text_batch)     # [2, 4, 64, 64]  两次前向合并跑

        eps_u, eps_c = eps.chunk(2)            # 各 [1, 4, 64, 64]
        eps = eps_u + cfg * (eps_c - eps_u)    # CFG 合成，[1, 4, 64, 64]

        x_t = sampler.step(eps, t, x_t)        # 更新到 x_(t−1)

    # ④ 解码回像素（一次）
    image = vae_decode(x_t)                    # [1, 3, 512, 512]
    return image.clamp(-1, 1)
```

**维度变化总表：**

| 步骤 | 张量 | 形状 |
|---|---|---|
| 提示词 | 文本字符串 | 任意长 |
| 分词 + CLIP | token / 文本嵌入 | `[77]` / `[1, 77, 768]` |
| 初始潜噪声 | $x_T$ | `[1, 4, 64, 64]` |
| U-Net 输入（CFG 合批） | $x_t$ × 2 | `[2, 4, 64, 64]` |
| U-Net 内部 | 下采样/上采样 | `[2,320,32,32]` → `[2,640,8,8]` → … |
| U-Net 输出 | 预测噪声 | `[2, 4, 64, 64]` |
| CFG 后 | 引导噪声 | `[1, 4, 64, 64]` |
| VAE 解码 | 生成图像 | `[1, 3, 512, 512]` |

---

## 6. DiT：用 Transformer 替换 U-Net

**DiT（Diffusion Transformer）** 把去噪骨干从 U-Net 换成纯 [[Transformer完整流程详解]] 结构，是 Sora、SD3、FLUX 等新一代模型的基础：

1. **Patchify**：把潜噪声 `[4, 64, 64]` 切成 patch（如 2×2 一块），每个 patch 拉平成一个 token——与 [[ViT完整流程详解]] 处理图片的方式完全一样
2. **Transformer Block 堆叠**：自注意力 + FFN，可扩展性极强（DiT-S/B/L/XL，参数量随算力线性涨）
3. **条件注入换成 adaLN-Zero**：时间步 $t$ 和文本嵌入不再走 Cross-Attention，而是调制每个 Block 的归一化层（缩放/平移/门控）
4. **跳连取消**：靠零初始化的门控（Zero-init gate）保证深网络可训，思想上是 [[ResNet详解]] 残差连接的变体

| | U-Net 骨干（SD 1.x/2.x） | DiT 骨干（Sora / SD3 / FLUX） |
|---|---|---|
| 结构 | 卷积 + 跳连 + attention | 纯 Transformer Block 堆叠 |
| 序列化 | 天然 2D 卷积 | patch → token，见 [[ViT完整流程详解]] |
| 可扩展性 | 受限 | 极强（算力换质量） |
| 视频生成 | 难（3D U-Net 笨重） | 时空 patch 统一处理，Sora 路线 |

> [!tip] 这也是理解视频世界模型的地基
> 把"一张图的潜噪声"换成"一段视频的时空潜噪声"，DiT 就成了视频生成模型。视频生成 = 给机器人一个可交互想象的**世界模型**：预测"如果机械臂这样动，画面会怎么变"，用于策略训练与规划，呼应 [[强化学习在机器人中的应用]]。

---

## 7. 常用参数速查

| 参数 | 典型值 | 作用 | 调大了会怎样 |
|---|---|---|---|
| Steps | 20–30 | 去噪步数 | 更慢，>40 通常无收益 |
| CFG Scale | 6–9 | 提示词引导强度 | 过饱和、构图僵硬 |
| Sampler | DPM++ 2M / Euler a | 去噪调度器 | 各有风格倾向 |
| 分辨率 | 512×512（SD1.5） | 潜空间 64×64 | 超出训练分辨率会出现重复人头 |
| Seed | 任意整数 | 初始噪声种子 | 固定 seed = 可复现同一张图 |

---

## 相关笔记

- [[2D扩散模型-DDPM完整流程详解]] —— 本文的前置原理（加噪/去噪/采样）
- [[Transformer完整流程详解]] / [[Self-Attention数学推导]] —— Cross-Attention 与 DiT 骨干
- [[ViT完整流程详解]] —— DiT 的 patchify 思想来源
- [[位置编码详解]] —— 时间嵌入细节
- [[强化学习在机器人中的应用]] —— Diffusion Policy 与世界模型
- [[3DGS完整流程详解]] —— 另一条"生成/重建"技术路线
- [[VLM视觉语言模型完整流程详解]] —— CLIP 文本编码器的另一个下游（VQA、视觉理解）
- [[VLA视觉语言动作模型完整流程详解]] —— π0 用扩散模型生成机器人连续动作
- [[任务与函数选型指南]] —— 生成任务的函数选型
