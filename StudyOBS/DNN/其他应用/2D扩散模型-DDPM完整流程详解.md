---
tags:
  - 深度学习
  - 扩散模型
  - DDPM
  - U-Net
  - 生成模型
  - PyTorch
created: 2026-08-21
aliases:
  - DDPM
  - 扩散模型完整流程
  - 去噪扩散概率模型
  - Denoising Diffusion
---

# 2D 扩散模型（DDPM）完整流程详解

> [!abstract] 概述
> 本文对照 [[CNN完整流程详解]]、[[Transformer完整流程详解]] 的结构，详细拆解 **DDPM（Denoising Diffusion Probabilistic Models，去噪扩散概率模型）** 从训练到生图的完整流程。以生成一张 64×64 的图片为例，配合 PyTorch 代码和逐阶段维度变化，讲清**前向加噪、U-Net 噪声预测、简化损失、反向采样**四大环节。
>
> 条件生成与文生图（Stable Diffusion）的完整流程见 [[Stable Diffusion与条件生成完整流程详解]]，三维重建方向的 [[3DGS完整流程详解]] 则是完全不同的另一条技术路线。
>
> **一句话总结**：扩散模型 = 先把一张清晰照片一步步泡进"噪声浑水"（前向过程），再训练一个网络学会**每次只擦掉一点点噪声**（训练），生图时从纯噪声出发一步步"洗"回清晰图像（反向采样）。

---

## 流程总览

```mermaid
flowchart TD
    subgraph TRAIN["训练阶段（每一步只做单步去噪）"]
        T0["训练图片 x₀<br/>[B, 3, 64, 64]"] --> T1["随机采样时间步 t ~ U(1,1000)<br/>随机采样噪声 ε ~ N(0,I)"]
        T1 --> T2["一步到位加噪（闭式解）<br/>x_t = √ᾱ_t·x₀ + √(1-ᾱ_t)·ε"]
        T2 --> T3["U-Net ε_θ(x_t, t)<br/>预测噪声 [B, 3, 64, 64]"]
        T3 --> T4["MSE 损失<br/>‖ε − ε_θ(x_t, t)‖²"]
        T4 --> T5["反向传播<br/>更新 U-Net 参数"]
        T5 --> T1
    end

    subgraph SAMPLE["采样阶段（生图时一步步去噪）"]
        S0["纯噪声 x_T ~ N(0,I)<br/>[1, 3, 64, 64]"] --> S1["U-Net 预测当前噪声<br/>ε_θ(x_t, t)"]
        S1 --> S2["减去一点噪声<br/>x_(t−1) = f(x_t, ε_θ)"]
        S2 --> S3{"t = 0 ?"}
        S3 -- "否，继续" --> S1
        S3 -- "是" --> S4["清晰图像 x₀<br/>[1, 3, 64, 64]"]
    end

    style TRAIN fill:#e1f5fe
    style SAMPLE fill:#fff3e0
    style S4 fill:#c8e6c9
```

> [!note] 训练和采样的不对称性
> 训练时**一步跳到任意 t**（靠闭式解），采样时却要**从 T 一路走到 0**。这就是扩散模型"训练快、生图慢"的根源：网络每次只学会去掉一小步噪声，生图只能小步慢走。

---

## 1. 生成模型在做什么

先和熟悉的图像识别对比，明确"方向反过来了"：

| | 图像识别（判别模型） | 图像生成（生成模型） |
|---|---|---|
| 输入 | 图片 `[3, H, W]` | 噪声（+ 可选条件，如文字） |
| 输出 | 类别标签 / 框 / 热力图 | 一张新图片 `[3, H, W]` |
| 典型模型 | [[CNN完整流程详解]]、[[ViT完整流程详解]] | GAN、VAE、**扩散模型** |
| 损失 | Cross-Entropy | 本质是"让生成的分布贴近真实数据分布" |

> [!example] 类比：学画 vs 学认画
> 图像识别像**考官**——看一张画，判断"这是猫还是狗"；图像生成像**画家**——凭空画出一只没人拍过的猫。考官只需指出对错，画家却要知道"猫长什么样"的全部细节，所以生成任务天生更难。

三大生成范式一览：

| 范式 | 核心思路 | 优点 | 缺点 |
|---|---|---|---|
| GAN | 生成器与判别器对抗博弈 | 生图快（一次前向） | 训练不稳、易模式坍塌 |
| VAE | 学一个潜空间，编码再解码 | 训练稳定 | 生成图偏模糊 |
| **扩散模型** | 加噪→学会一步步去噪 | 质量最高、训练稳定 | 采样慢（需多步迭代） |

> [!example] 类比：三种画师
> - **GAN** 是两个画师互相较劲——一个画假画，一个鉴假，越练越强，但也容易闹翻（训练崩溃）。
> - **VAE** 是先拍照存档再冲洗照片——流程稳，但照片总有点糊。
> - **扩散模型** 是修复古画的老师傅——先看一幅褪色严重的画，练习"只恢复一层"，练成之后，从最烂的底稿开始一层层修复，最终还原出以假乱真的名画。

---

## 2. 前向扩散过程：把清晰图泡进噪声

### 2.1 一步一小勺噪声

定义 $T=1000$ 个时间步。每一步给图片加**一点点**高斯噪声：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t;\ \sqrt{1-\beta_t}\, x_{t-1},\ \beta_t I\right)
$$

- $\beta_t$：噪声计划（noise schedule），从 $\beta_1 = 10^{-4}$ 线性增长到 $\beta_T = 0.02$
- $\sqrt{1-\beta_t}$ 让图片**逐渐变暗**，防止累加噪声后幅值爆炸

```python
T = 1000
betas = torch.linspace(1e-4, 0.02, T)          # 噪声计划
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)  # ᾱ_t = α_1·α_2·…·α_t
```

### 2.2 关键技巧：一步跳到任意 t

如果按公式一步步加噪到 $t=700$，要循环 700 次。好在数学上可以**一步到位**。记 $\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$，则：

$$
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \varepsilon,\quad \varepsilon \sim \mathcal{N}(0, I)
$$

```python
def q_sample(x0, t, noise):
    """一步把 x0 加噪到第 t 步"""
    sqrt_ab = torch.sqrt(alphas_cumprod[t])        # √ᾱ_t    [B]
    sqrt_1mab = torch.sqrt(1 - alphas_cumprod[t])  # √(1-ᾱ_t) [B]
    # reshape 成 [B,1,1,1] 以便广播到 [B,3,64,64]
    return sqrt_ab.view(-1,1,1,1) * x0 + sqrt_1mab.view(-1,1,1,1) * noise
```

| 时间步 t | $\bar\alpha_t$（近似） | 图像状态 |
|---|---|---|
| 0 | 1.00 | 原始清晰图 |
| 100 | ~0.95 | 轻微噪点 |
| 500 | ~0.40 | 明显花掉，隐约可见轮廓 |
| 900 | ~0.02 | 几乎纯噪声 |
| 1000 | ~0.00 | 完全纯噪声 |

> [!example] 类比：墨水滴进清水
> 前向过程就像往一杯清水里滴墨水：滴一滴（t=100）水只是微微变色；滴到 t=500 时还能隐约看到原来的颜色；滴到 t=1000 时整杯水彻底变黑，再也看不出原色。**训练目标就是学会"逆向滴墨"——把浑水一步步还原成清水。**

---

## 3. 去噪网络：U-Net

U-Net 是扩散模型的"老师傅"，输入带噪图 $x_t$ 和时间步 $t$，输出**预测的噪声** $\varepsilon_\theta(x_t, t)$，形状与输入完全相同。

### 3.1 整体结构

```mermaid
flowchart LR
    X["x_t [B,3,64,64]"] --> E1["下采样块1<br/>[B,64,32,32]"] --> E2["下采样块2<br/>[B,128,16,16]"] --> E3["下采样块3<br/>[B,256,8,8]"]
    E3 --> MID["瓶颈 ResBlock×2<br/>[B,256,8,8]"]
    MID --> D3["上采样块3<br/>[B,128,16,16]"] --> D2["上采样块2<br/>[B,64,32,32]"] --> D1["上采样块1<br/>[B,64,64,64]"]
    D1 --> OUT["Conv 3×3 输出层<br/>[B,3,64,64] 预测噪声"]
    E1 -. "skip 跳连拼接" .-> D1
    E2 -. "skip 跳连拼接" .-> D2
    E3 -. "skip 跳连拼接" .-> D3
    T["时间步 t"] --> TEMB["正弦嵌入 + MLP<br/>[B, 256]"]
    TEMB -. "逐块注入" .-> E1
    TEMB -. "逐块注入" .-> MID
    TEMB -. "逐块注入" .-> D1
```

**形状变化**：`[B,3,64,64]` → `[B,64,32,32]` → `[B,128,16,16]` → `[B,256,8,8]`（瓶颈）→ 原路上采样 → `[B,3,64,64]`

### 3.2 三个关键设计

**（1）Skip Connection 跳连**——编码器每层特征直接拼接到解码器对应层。思想与 [[ResNet详解]] 的残差连接一脉相承：浅层保留像素级细节（高频信息），深层语义抽象，去噪需要**两者结合**——语义判断"这里该是什么"，细节负责"精确画出来"。

**（2）时间嵌入**——网络必须知道"现在是第几步"：去噪 t=900 时该大刀阔斧，t=50 时该精雕细琢。做法与 [[位置编码详解]] 完全同源：

```python
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
        args = t.float().view(-1, 1) * freqs.view(1, -1)      # [B, half]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, dim]

time_mlp = nn.Sequential(
    SinusoidalTimeEmbedding(256),
    nn.Linear(256, 256),
    nn.SiLU(),          # 扩散模型标配激活函数，见 [[任务与函数选型指南]]
    nn.Linear(256, 256),
)
```

**（3）残差块注入时间信息**——每个 ResBlock 里，时间嵌入经一个 Linear 层加到特征图上：

```python
class ResBlock(nn.Module):
    def forward(self, x, t_emb):
        h = self.block1(x)                    # GN → SiLU → Conv
        h = h + self.time_proj(t_emb)[:, :, None, None]  # 注入时间信息
        h = self.block2(h)                    # GN → SiLU → Conv
        return h + self.shortcut(x)           # 残差连接，呼应 [[ResNet详解]]
```

> [!tip] 为什么扩散模型用 GroupNorm 而不是 BatchNorm？
> 生成任务 batch 通常很小（甚至逐样本生成），BatchNorm 的批统计量不稳定；GroupNorm 的统计量只依赖单样本自身，天然适合。详见 [[BatchNorm详解]]。

---

## 4. 训练目标：只预测噪声

### 4.1 从概率到 MSE

DDPM 的理论推导（变分下界 ELBO）比较绕，但最终结论极其简洁——训练损失就是一个**均方误差**：

$$
L_{\text{simple}} = \mathbb{E}_{x_0,\, t,\, \varepsilon}\left[\ \big\|\ \varepsilon - \varepsilon_\theta\big(\underbrace{\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon}_{x_t},\ t\big)\ \big\|^2\ \right]
$$

翻译成人话：**拿一张干净图，随机加噪到随机时刻，让网络猜"我刚才加了什么噪声"，猜得越准越好。**

> [!note] 为什么预测噪声而不是直接预测干净图？
> 损失也可写成让网络直接预测 $x_0$（每步先估干净图再反推），两者数学上等价。但预测噪声更稳：噪声是纯高斯分布，尺度固定、与内容无关；而预测 $x_0$ 的误差会随图像内容变化，不同数据集上不好平衡。

### 4.2 完整训练循环

```python
model = UNet(base_channels=64)                    # ~35M 参数
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)  # 优化器对比见 [[优化器对比]]

for x0 in dataloader:                             # x0: [B, 3, 64, 64]
    B = x0.shape[0]
    t = torch.randint(1, T, (B,), device=x0.device)   # 随机时间步
    noise = torch.randn_like(x0)                       # 随机噪声 ε
    x_t = q_sample(x0, t, noise)                       # 一步加噪

    pred_noise = model(x_t, t)                         # U-Net 预测噪声
    loss = F.mse_loss(pred_noise, noise)               # 简化目标

    optimizer.zero_grad()
    loss.backward()          # 反向传播机制见 [[反向传播详解]]
    optimizer.step()
```

训练好的 U-Net 才是扩散模型的全部——所谓"模型"，就是这个去噪网络；扩散过程本身没有任何需要学习的参数。

---

## 5. 反向采样：从纯噪声洗回图像

### 5.1 采样公式

有了训练好的 $\varepsilon_\theta$，从 $x_T \sim \mathcal{N}(0,I)$ 出发，每步这样走：

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t, t)\right) + \sigma_t z,\quad z \sim \mathcal{N}(0, I)
$$

拆开看三件事：
1. **估计噪声再减掉**：$\varepsilon_\theta$ 猜出当前图里的噪声，从 $x_t$ 中扣掉一部分
2. **缩放回原幅度**：$\frac{1}{\sqrt{\alpha_t}}$ 补偿前向过程的变暗
3. **加回一点新噪声**（t>1 时）：保证生成多样性，避免所有图都收敛到同一个"均值脸"

### 5.2 完整采样循环

```python
@torch.no_grad()
def ddpm_sample(model, image_size=64, channels=3):
    model.eval()
    x = torch.randn(1, channels, image_size, image_size)   # x_T: 纯噪声

    for t in reversed(range(T)):                           # t = 999, 998, …, 0
        t_batch = torch.full((1,), t)
        pred_noise = model(x, t_batch)                     # 预测当前噪声

        alpha_t, beta_t = alphas[t], betas[t]
        alpha_bar_t = alphas_cumprod[t]

        mean = (x - beta_t / torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_t)
        if t > 0:
            x = mean + torch.sqrt(beta_t) * torch.randn_like(x)  # 加回小噪声
        else:
            x = mean                                        # 最后一步不加
    return x.clamp(-1, 1)                                   # [-1,1] → 像素图
```

### 5.3 DDIM：1000 步太慢，跳步走

DDPM 每生成一张图要跑 1000 次 U-Net，太慢。**DDIM** 发现：只要把采样公式里的随机噪声项去掉（变成确定性过程），就可以**跳步**——只在 $\{999, 949, 899, \dots\}$ 等 50 个点上更新，质量几乎不降：

| 采样器 | 步数 | 是否随机 | 特点 |
|---|---|---|---|
| DDPM | 1000 | 是 | 原版，最慢 |
| DDIM | 20–50 | 否（可设） | 跳步加速，生图可控可复现 |
| DPM-Solver / Euler | 20–30 | 否 | 现代主流，更少步数更好质量 |

---

## 6. 维度变化总表

| 阶段 | 张量 | 形状 |
|---|---|---|
| 训练输入 | 干净图 $x_0$ | `[B, 3, 64, 64]` |
| 训练采样 | 时间步 / 噪声 | `[B]` / `[B, 3, 64, 64]` |
| 一步加噪 | $x_t$ | `[B, 3, 64, 64]` |
| 时间嵌入 | $t$ → embedding | `[B]` → `[B, 256]` |
| U-Net 编码 | 逐层下采样 | `[B,64,32,32]` → `[B,256,8,8]` |
| U-Net 解码 | 逐层上采样 + skip 拼接 | `[B,256,8,8]` → `[B,64,64,64]` |
| U-Net 输出 | 预测噪声 | `[B, 3, 64, 64]` |
| 损失 | MSE | 标量 |
| 采样起点 | $x_T$ | `[1, 3, 64, 64]` |
| 采样终点 | 生成图 $x_0$ | `[1, 3, 64, 64]` |

---

## 7. 与机器人 / 具身智能的联系

扩散模型早已不止于画图，它和机器人控制直接相关：

- **Diffusion Policy**：把"机器人下一步动作序列"当成要去噪的对象——动作空间里的扩散模型。输入当前观测（机械臂相机画面、关节状态），从随机动作噪声一步步去噪出平滑、多模态的动作轨迹，是目前机器人操作（抓取、叠布）的主流策略之一，详见 [[强化学习在机器人中的应用]]。
- **世界模型 / 视频生成**：把 $x$ 从"一张图"换成"一段视频帧序列"，扩散模型就变成视频生成器（Sora、Genie 类工作），可作为机器人训练的**虚拟环境**——预测"如果我这样做，世界会变成什么样"。
- **数据增强**：真实机器人数据昂贵，扩散模型可生成新的训练场景图像，扩充视觉策略的训练集。

> [!tip] 学习路线建议
> 想吃透现代扩散模型，按 **本文（DDPM 原理）→ [[Stable Diffusion与条件生成完整流程详解]]（潜空间 + 文本条件 + DiT）** 的顺序读，再用 [[PyTorch基础]] 动手跑一个 64×64 的小模型（如 CIFAR-10），比看十遍公式都有用。

---

## 相关笔记

- [[Stable Diffusion与条件生成完整流程详解]] —— 潜空间扩散、文本条件、CFG、DiT
- [[3DGS完整流程详解]] —— 另一种"生成"路线：三维场景重建与实时渲染
- [[ResNet详解]] —— U-Net 跳连的思想源头
- [[位置编码详解]] —— 时间嵌入的孪生兄弟
- [[Transformer完整流程详解]] / [[ViT完整流程详解]] —— DiT 的骨干基础
- [[任务与函数选型指南]] —— 扩散模型为什么配 SiLU + MSE
- [[优化器对比]] / [[反向传播详解]] —— 训练基础设施
