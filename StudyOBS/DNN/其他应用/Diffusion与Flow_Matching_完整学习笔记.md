---
title: "Diffusion 与 Flow Matching：从图像生成到 VLA 动作生成"
date: 2026-12-10
tags:
  - AI/生成模型
  - AI/Diffusion
  - AI/FlowMatching
  - Robotics/VLA
  - Robotics/WorldModel
aliases:
  - 扩散模型与流匹配学习笔记
  - VLA连续动作生成原理
  - Diffusion and Flow Matching
---

# Diffusion 与 Flow Matching：从图像生成到 VLA 动作生成

> [!abstract] 笔记定位
> 汇总本次对话关于 Diffusion、Flow Matching、VLA、自回归动作 Token、Latent Diffusion、VAE、CLIP、CFG、DiT、Planner/Tracker 的全部核心问题。重点不是记忆公式，而是理解训练数据如何构造、网络究竟预测什么、推理如何从纯噪声生成数据，以及这些技术为什么能共享同一套数学思想。
>
> 本文使用 Obsidian 支持的 Markdown、MathJax 公式、Mermaid 流程图与 Python 伪代码。原对话的交互式示意改写为可长期保存的公式、表格与数值例子。

## 目录

- [[#1. AI 技术体系：这些概念属于哪一层？]]
- [[#2. VLA 的输入、输出与 Action Chunk]]
- [[#3. 自回归 VLA 如何生成离散动作 Token？]]
- [[#4. Diffusion：正向扩散与噪声调度]]
- [[#5. Diffusion：完整训练过程]]
- [[#6. Diffusion：完整推理与部署过程]]
- [[#7. 为什么预测总噪声仍需要逐步去噪？]]
- [[#8. 纯噪声为什么能够生成真实数据？]]
- [[#9. 图像生成：Pixel Diffusion 与 Latent Diffusion]]
- [[#10. CLIP、Transformer 与文本条件]]
- [[#11. CFG：为什么需要无条件预测？]]
- [[#12. Flow Matching：从零理解流匹配]]
- [[#13. Flow Matching：完整训练流程]]
- [[#14. Flow Matching：完整推理流程]]
- [[#15. Flow Matching 为什么不能直接一步生成？]]
- [[#16. 两种合法动作的数学实例]]
- [[#17. Diffusion 与 Flow Matching 的统一数学视角]]
- [[#18. VLA 的网络架构与参数冻结策略]]
- [[#19. π₀ 的 Flow Matching 实现]]
- [[#20. 机器人部署：生成时间与物理时间]]
- [[#21. 与轨迹优化、MPC、Tracker 及 Cost Model 的关系]]
- [[#22. 图像、视频、世界模型与 VLA 的统一视角]]
- [[#23. 高频疑问与易混淆概念]]
- [[#24. 公式速查与复习路线]]
- [[#25. 论文与源码参考]]

---

## 1. AI 技术体系：这些概念属于哪一层？

不同的技术往往不是相互替代的，而是解决不同层面的问题。

| 层面 | 解决的问题 | 代表技术 |
|---|---|---|
| 模型任务 | 我要构建什么能力？ | VLM、VLA、World Model、图像生成模型 |
| 生成建模 | 如何从分布中生成数据？ | Autoregressive、Diffusion、Flow Matching、GAN |
| 网络架构 | 神经网络如何处理信息？ | Transformer、CNN、U-Net、MLP、DiT |
| 数据表示 | 数据用什么形式表示？ | 连续动作、离散 Token、图像 Latent、视频 Latent |
| 训练目标 | 模型学习什么？ | Cross Entropy、Noise MSE、Velocity MSE |
| 训练策略 | 哪些参数更新、如何更新？ | 模仿学习、联合训练、冻结、LoRA、Knowledge Insulation、RL 后训练 |
| 数值求解 | 推理时怎样推进生成状态？ | DDPM、DDIM、DPM-Solver、Euler、Heun |
| 部署执行 | 如何将结果用于实际控制？ | Action Chunk、滚动时域、Tracker、MPC |

```mermaid
flowchart TD
    A[模型任务] --> B[生成建模范式]
    B --> C1[Autoregressive]
    B --> C2[Diffusion]
    B --> C3[Flow Matching]
    C2 --> D[U-Net 或 Transformer]
    C3 --> D
    C1 --> E[Transformer 等]
    D --> F[噪声或速度预测等训练目标]
    E --> G[Token 预测等训练目标]
    F --> H[采样器或 ODE 求解器]
    H --> I[生成图像、视频、动作等]
```

> [!important] 核心区别
> Diffusion 和 Flow Matching 是关系密切的生成建模方法；Transformer 是网络架构；DiT 是使用 Transformer 实现扩散生成网络的架构思想，也常被扩展用于 Flow Matching。VLA 则是模型任务类型。它们不在同一层级。

### 1.1 统一目标：学习条件概率分布

文生图学习：

$$p(X\mid L)$$

VLA 学习：

$$p(A\mid I,L,q)$$

动作条件世界模型可以学习：

$$p(s_{n+1:n+H}\mid s_n,a_{n:n+H-1})$$

生成模型不是必然给定一个唯一正确的答案，而是试图学习在条件约束下所有可能的合理结果的分布。

---

## 2. VLA 的输入、输出与 Action Chunk

VLA = Vision-Language-Action，视觉—语言—动作模型。

典型输入：当前图像 $I$、语言指令 $L$、机器人状态 $q$。机器人状态可能包含关节角、速度、末端位姿、夹爪状态。具体模型也可能使用多视角、历史观测或其他传感器。

令条件为 $C=(I,L,q)$，或者用 $C$ 表示它们编码后的特征（下文按语境区分）。

假设每个动作是 7 维：

$$a_n=[\Delta x,\Delta y,\Delta z,\Delta r_x,\Delta r_y,\Delta r_z,g]$$

这只是示例。实际动作可以是关节位置、增量、末端位姿等，旋转也可用其他表示。

预测未来 $H=50$ 个控制时间步：

$$A=[a_n,a_{n+1},\ldots,a_{n+49}]\in\mathbb R^{50\times7}$$

称为 **Action Chunk（动作块）**。模型一次生成未来一段动作，而非一定只生成单步动作。

```mermaid
flowchart LR
    I[图像] --> V[视觉语言条件编码]
    L[语言] --> V
    Q[机器人状态] --> E[Action Expert]
    V --> E
    N[随机噪声 H×D] --> E
    E --> S[反复采样或积分]
    S --> A[未来 H×D 动作块]
```

### 2.1 为什么不用普通 MSE 直接回归动作？

普通确定性回归 $\hat A=f_\theta(C)$ 在 MSE 下的理想最优解是条件均值：

$$f^*(C)=\mathbb E[A\mid C]$$

如果绕过障碍物有两条有效路线：左侧和右侧，平均轨迹可能直接穿过障碍物。生成模型可以建模多模态分布，从其中采样某一种合理动作。

直接回归并非不能用；当任务基本只有一种动作模式时，它可能简单、高效。生成模型也不天然保证无碰撞或动力学可行。

---

## 3. 自回归 VLA 如何生成离散动作 Token？

### 3.1 原版 OpenVLA 的动作离散化

将每个连续动作维度归一化后量化为离散区间（通常以 256 个 bins 描述），再映射到语言模型词表的动作 Token。

例如，假设使用 [-1,1] 上的 256 个等宽区间：

| 维度 | 连续值 | 示例 Bin 编号 |
|---|---:|---:|
| Δx | 0.18 | 151 |
| Δy | -0.32 | 87 |
| Δz | 0.56 | 199 |
| Δrx | 0.12 | 143 |
| Δry | -0.08 | 117 |
| Δrz | 0.24 | 158 |
| g | 1.00 | 255 |

表中编号是等宽量化示意，不等于 OpenVLA 具体词表 Token ID；具体边界与反量化以实现为准。

### 3.2 一次输出的是一个 Token，还是完整 7 维动作？

原版 OpenVLA 的标准自回归动作解码中，一个动作维度对应一个 Token：

$$p(z_1,\ldots,z_7\mid C)=\prod_{i=1}^{7}p(z_i\mid C,z_{<i})$$

因此，通常需要连续生成 7 个动作 Token，再反量化为一个完整的 7 维 Action（不计其他特殊 Token）。一次模型调用可以在内部完成整个生成循环，但单次自回归 Token 预测不等于一个完整 Action。

如果朴素地将 50 帧 × 7 维全部离散化，就需要 350 个动作 Token 的串行生成；这不是原版 OpenVLA 固定输出 50 帧的意思，而是用来比较计算方式。

Diffusion / Flow Matching 每次网络前向可联合处理整段 50×7 的连续动作，假设 10 次迭代，便是 10 次动作生成网络调用，而非 350 次 Token 预测。实际延迟还取决于模型大小、缓存、硬件与每次计算量。

### 3.3 自回归不等于每个 Token 对应一个动作维度

π₀-FAST 使用 DCT（离散余弦变换）、量化及 BPE 压缩等方式，将动作序列编码成更短的 Token 序列。一个 Token 不一定对应单个关节或单帧。

**Autoregressive 定义生成的先后依赖；Tokenizer 定义数据怎样编码。**

训练通常用 teacher forcing 和交叉熵损失；部署才需要逐 Token 生成。

---

## 4. Diffusion：正向扩散与噪声调度

以下以经典 DDPM 的 ε-prediction 为主线，$X$ 可以表示动作、图像或 Latent。时间下标 $k$ 是扩散时间，不是机器人物理时间。

### 4.1 三个容易混淆的参数

| 符号 | 含义 | 如何得到 |
|---|---|---|
| $K$ | 扩散总步数 | 人为设定 |
| $\beta_k$ | 第 k 步新增噪声的方差系数 | 噪声调度策略设定 |
| $\alpha_k$ | 第 k 步信号保留的平方系数 | $1-\beta_k$ |
| $\bar\alpha_k$ | 从第 0 步至第 k 步的累计信号平方系数 | $\prod_{i=1}^k\alpha_i$ |

$$\boxed{\alpha_k=1-\beta_k,\qquad\bar\alpha_k=\prod_{i=1}^k\alpha_i}$$

定义 $\bar\alpha_0=1$。

标准 DDPM 中，$K$、$\beta$ 调度是超参数；$\alpha$、$\bar\alpha$ 是推导量，不是网络学出来的。信号的实际振幅系数是 $\sqrt{\bar\alpha_k}$，噪声的标准差系数是 $\sqrt{1-\bar\alpha_k}$。只有当信号方差为 1 等条件成立时，才能将这两个平方系数直接解释为方差占比。

### 4.2 单步加噪公式

$$\boxed{X_k=\sqrt{\alpha_k}X_{k-1}+\sqrt{\beta_k}\epsilon_k,\quad\epsilon_k\sim\mathcal N(0,I)}$$

每步噪声独立采样，正向过程不需要神经网络。

对应的条件概率：

$$q(X_k\mid X_{k-1})=\mathcal N(\sqrt{\alpha_k}X_{k-1},\beta_k I)$$

### 4.3 为什么累计系数要相乘？

假设每步 $\alpha=0.9,\beta=0.1$。

$$X_1=\sqrt{0.9}X_0+\sqrt{0.1}\epsilon_1$$

$$\begin{aligned}
X_2&=\sqrt{0.9}X_1+\sqrt{0.1}\epsilon_2\\
&=0.9X_0+\sqrt{0.09}\epsilon_1+\sqrt{0.1}\epsilon_2
\end{aligned}$$

独立高斯噪声的加权和仍是高斯，方差为 $0.09+0.1=0.19$。定义一个等价的标准高斯噪声 $\epsilon$：

$$X_2=\sqrt{0.81}X_0+\sqrt{0.19}\epsilon$$

其中 $\bar\alpha_2=0.9\times0.9=0.81$。

推广到任意 k，得到最常用的闭式公式：

$$\boxed{X_k=\sqrt{\bar\alpha_k}X_0+\sqrt{1-\bar\alpha_k}\epsilon,\quad\epsilon\sim\mathcal N(0,I)}$$

或者：

$$q(X_k\mid X_0)=\mathcal N(\sqrt{\bar\alpha_k}X_0,(1-\bar\alpha_k)I)$$

这是相同的边缘条件分布，不表示用同一个 $\epsilon$ 就复现了原先每个 Markov 加噪步的完整联合轨迹。

### 4.4 具体数值：固定 α=0.9

| k | $\bar\alpha_k=0.9^k$ | $1-\bar\alpha_k$ |
|---:|---:|---:|
| 0 | 1 | 0 |
| 1 | 0.9 | 0.1 |
| 2 | 0.81 | 0.19 |
| 5 | 0.59049 | 0.40951 |
| 10 | 0.348678 | 0.651322 |
| 50 | 0.005154 | 0.994846 |
| 100 | 0.00002656 | 0.99997344 |

随着累计信号系数趋近零，$X_K\approx\epsilon$。不是每种调度都保证这一点，需选择足够的噪声终点。

### 4.5 工程中如何设置 β？

经典 DDPM 示例：1000 步，β 从 0.0001 线性增加到 0.02。

```python
import torch
K = 1000
betas = torch.linspace(1e-4, 0.02, K)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)
# Python 索引 0 对应数学公式 k=1
```

此设置下最后的累计信号系数约为 $4.04\times10^{-5}$。也可采用 cosine schedule 等调度。调度影响不同信噪比的学习与采样表现。

信噪比（系数意义上）为：

$$\mathrm{SNR}_k=\frac{\bar\alpha_k}{1-\bar\alpha_k}$$

### 4.6 为什么训练不需要逐步加噪 1000 次？

闭式公式可以直接从 $X_0$ 采样任意 k 的 $X_k$。因此训练时随机抽取一个时间步即可，不必运行完整正向链，也不必先进行完整反向生成。

---

## 5. Diffusion：完整训练过程

### 5.1 数据集如何构造（以 VLA 为例）

遥操作或其他示范方法收集 Episode：

$$\mathcal D=\{L,(I_n,q_n,a_n)_{n=1}^{N}\}$$

假设 Episode 有 500 帧，预测未来 50 帧。选取第 100 帧作为决策起点：

$$C=(I_{100},L,q_{100})$$

$$A_0=[a_{100},a_{101},\ldots,a_{149}]$$

未来动作是 Ground Truth，不代表模型要看未来相机图像。可以使用历史观测窗口，但部署时不能依赖不可获得的未来观测。切分训练/验证集时宜按 Episode 或任务划分，避免相邻重叠窗口泄漏。

### 5.2 网络输入、输出与 Loss

1. 归一化真实动作 $A_0\in\mathbb R^{H\times D}$。
2. 编码观测得到条件特征 $C$。
3. 随机采样 $k\in\{1,\ldots,K\}$，并采样与动作形状一致的标准高斯噪声 $\epsilon$。
4. 计算 $A_k=\sqrt{\bar\alpha_k}A_0+\sqrt{1-\bar\alpha_k}\epsilon$。
5. 网络预测 $\hat\epsilon=\epsilon_\theta(A_k,k,C)$。
6. 计算 MSE 并反向传播。

$$\boxed{\mathcal L_{\mathrm{DDPM}}=\mathbb E_{A_0,k,\epsilon,C}[\|\epsilon-\epsilon_\theta(A_k,k,C)\|^2]}$$

```mermaid
flowchart TD
    D[示范数据] --> C[当前观测与语言]
    D --> A[真实未来动作 A0]
    C --> V[条件编码器]
    A --> N[随机 k 与累计噪声 ε]
    N --> X[构造带噪动作 Ak]
    V --> M[去噪网络]
    X --> M
    M --> P[预测累计标准化噪声]
    N --> T[真实噪声标签]
    T --> L[MSE Loss]
    P --> L
    L -.反向传播.-> M
    L -.可选梯度.-> V
```

动作网络可使用 1D U-Net、CNN 或 Transformer。例如，将每帧 7 维动作投影到 1024 维，形成 50 个动作特征 Token，再使用注意力机制融合时间与条件信息，最后投影回 50×7。维度仅为示意。

### 5.3 MSE 数值例子

$$\epsilon=\begin{bmatrix}0.2&-0.5\\0.8&0.3\\-0.7&0.1\end{bmatrix},\qquad
\hat\epsilon=\begin{bmatrix}0.1&-0.3\\0.7&0.5\\-0.4&0\end{bmatrix}$$

$$\mathrm{MSE}=\frac{0.01+0.04+0.01+0.04+0.09+0.01}{6}=0.03333$$

梯度更新：$\theta\leftarrow\theta-\eta\nabla_\theta\mathcal L$。

### 5.4 训练伪代码

```python
import torch
import torch.nn.functional as F

# betas, alphas, alpha_bars 预先计算，并放到正确设备上
for batch in dataloader:
    actions = normalize(batch['actions'])  # [B, H, D]
    condition = encoder(batch['observation'])
    noise = torch.randn_like(actions)
    k = torch.randint(0, K, (actions.shape[0],), device=actions.device)
    ab = alpha_bars[k][:, None, None]       # 广播到动作维度
    noisy = ab.sqrt() * actions + (1 - ab).sqrt() * noise
    pred_noise = denoiser(noisy, k, condition)
    loss = F.mse_loss(pred_noise, noise)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

同一网络在不同 k 上共享参数。MSE 的数学等价形式也可按元素平均或加权。其他 Diffusion 实现可能直接预测 $X_0$、v-parameterization 或 Score，而不一定预测 ε。

---

## 6. Diffusion：完整推理与部署过程

### 6.1 推理的起点

当前只有条件 $C$，没有真实未来动作。初始化：

$$A_K\sim\mathcal N(0,I)$$

例如 `torch.randn(1, 50, 7)`。这里不包含任何已经存在的真实动作，也不能直接交给机器人执行。

### 6.2 网络和 Scheduler 的职责

网络预测累计标准化噪声：

$$\hat\epsilon_k=\epsilon_\theta(A_k,k,C)$$

Scheduler 负责根据预测噪声及预先定义的调度，计算下一步带噪动作。

标准 DDPM 的反向均值：

$$\boxed{\mu_\theta(A_k,k,C)=\frac1{\sqrt{\alpha_k}}\left(A_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}\hat\epsilon_k\right)}$$

例如选择 DDPM 的后验方差：

$$\tilde\beta_k=\frac{1-\bar\alpha_{k-1}}{1-\bar\alpha_k}\beta_k$$

反向采样：

$$\boxed{A_{k-1}=\mu_\theta+\sqrt{\tilde\beta_k}z,\quad z\sim\mathcal N(0,I)}$$

最后一步不再加入随机项。也有其他固定方差或学习方差的实现。

### 6.3 这个反向公式从哪里来？

如果已知真实干净数据 $A_0$，正向高斯 Markov 链的后验可以精确计算：

$$q(A_{k-1}\mid A_k,A_0)=\mathcal N(\tilde\mu_k,\tilde\beta_k I)$$

$$\tilde\mu_k=\frac{\sqrt{\bar\alpha_{k-1}}\beta_k}{1-\bar\alpha_k}A_0+\frac{\sqrt{\alpha_k}(1-\bar\alpha_{k-1})}{1-\bar\alpha_k}A_k$$

推理时没有 $A_0$，用网络估计：

$$\hat A_0=\frac{A_k-\sqrt{1-\bar\alpha_k}\hat\epsilon_k}{\sqrt{\bar\alpha_k}}$$

把 $\hat A_0$ 代入后验均值，化简即得上面的 $\mu_\theta$。

这解释了为什么网络预测的是相对 $A_0$ 的累计噪声，却可以计算相邻时间步的反向更新。

严格地说，真实的 $q(A_{k-1}\mid A_k,C)$ 是对所有可能 $A_0$ 的后验进行边缘化，通常不是单个高斯；经典 DDPM 用高斯反向核近似它。细小的扩散步有助于这种近似。

### 6.4 反向更新的具体数值例子

取 $A_k=0.16$、$\alpha_k=0.9$、$\beta_k=0.1$、$\bar\alpha_k=0.36$，网络预测 $\hat\epsilon_k=-0.4$。

直接预测干净动作：

$$\hat A_0=\frac{0.16-0.8(-0.4)}{0.6}=0.8$$

但 DDPM 的一步均值是：

$$\mu_k=\frac{0.16-\frac{0.1}{0.8}(-0.4)}{\sqrt{0.9}}\approx0.22136$$

为了演示暂取随机项为零，则 $A_{k-1}=0.22136$。

下一次把新的 $A_{k-1}$ 与新的 k 输入同一个网络，重新预测累计噪声，再更新。真实采样不保证每个维度都单调接近最终值。

```mermaid
flowchart TD
    N[纯高斯噪声] --> M[去噪网络: 当前 Ak + k + C]
    M --> P[预测累计噪声]
    P --> S[Scheduler 反向更新]
    S --> J{是否到达终点?}
    J -->|否| M
    J -->|是| A[最终动作块]
    A --> R[反归一化与控制器执行]
```

### 6.5 训练 1000 步，推理也必须 1000 步吗？

不必。DDIM 可以使用较稀疏的时间步，DPM-Solver 等也可以加速采样。

例如确定性 DDIM（η=0），从当前 k 跳到较低时间 j：

$$\hat A_0=\frac{A_k-\sqrt{1-\bar\alpha_k}\hat\epsilon_k}{\sqrt{\bar\alpha_k}}$$

$$A_j=\sqrt{\bar\alpha_j}\hat A_0+\sqrt{1-\bar\alpha_j}\hat\epsilon_k$$

这不是把普通 DDPM 单步公式的 k 直接跳过，而是使用匹配的采样公式。实际步数需根据模型和任务权衡。Diffusion Policy 真实机器人实验曾使用 100 个扩散训练步、10 次 DDIM 推理迭代。

### 6.6 完整 DDPM 推理伪代码

```python
# alpha_bars[0] 对应数学 k=1
A = torch.randn(1, H, D, device=device)
condition = encode_current_observation()
with torch.no_grad():
    for i in reversed(range(K)):
        k = torch.full((A.shape[0],), i, device=A.device, dtype=torch.long)
        eps_hat = denoiser(A, k, condition)
        alpha, beta, ab = alphas[i], betas[i], alpha_bars[i]
        mean = (A - beta / (1 - ab).sqrt() * eps_hat) / alpha.sqrt()
        if i > 0:
            var = beta * (1 - alpha_bars[i - 1]) / (1 - ab)
            A = mean + var.sqrt() * torch.randn_like(A)
        else:
            A = mean
final_actions = denormalize(A)
```

使用 Hugging Face Diffusers 的接口时，训练可用 `DDPMScheduler.add_noise`，推理可用配置匹配的 `DDIMScheduler.step`（根据具体采样器处理初始噪声与输入缩放）。这些都是原理代码，不是机器人安全控制的完整可部署程序。

---

## 7. 为什么预测总噪声仍需要逐步去噪？

### 7.1 预测的是总噪声还是单步噪声？

经典 ε-prediction 的标签是相对于干净 $A_0$ 的 **累计标准化噪声**：

$$\epsilon=\frac{A_k-\sqrt{\bar\alpha_k}A_0}{\sqrt{1-\bar\alpha_k}}$$

它不是第 k 步新增的 $\epsilon_k$，也不是把所有单步噪声直接相加。累计噪声在 $A_k$ 中的实际加性分量是 $\sqrt{1-\bar\alpha_k}\epsilon$。

### 7.2 一次性还原的误差放大

从闭式公式直接移项：

$$\hat A_0=\frac{A_k-\sqrt{1-\bar\alpha_k}\hat\epsilon}{\sqrt{\bar\alpha_k}}$$

减去真实值可得：

$$\boxed{\hat A_0-A_0=-\sqrt{\frac{1-\bar\alpha_k}{\bar\alpha_k}}(\hat\epsilon-\epsilon)}$$

若噪声预测误差固定为 0.05：

| $\bar\alpha_k$ | 放大倍数 | 最终动作绝对误差 |
|---:|---:|---:|
| 0.99 | 0.1005 | 0.0050 |
| 0.5 | 1 | 0.05 |
| 0.1 | 3 | 0.15 |
| 0.01 | 9.95 | 0.4975 |
| 0.0001 | 99.995 | 4.99975 |

这说明接近纯噪声时，直接还原 $A_0$ 对噪声预测误差特别敏感。但误差放大只是一个解释；更根本的是高噪声下可能有很多合理的干净动作，一次估计通常得到条件均值。

### 7.3 为什么每一步要重新预测？

因为当前状态 $A_k$、时间 k、相应的条件概率分布都变了。模型不是先预测一次总噪声，再平均分成 1000 份扣除，而是每次重新估计当前噪声水平下的统计信息。

---

## 8. 纯噪声为什么能够生成真实数据？

> [!important] 最本质的认知
> Diffusion 不是恢复一个藏在纯噪声里的真实样本，而是利用训练学到的概率分布规律，从简单分布生成新样本。知识位于网络参数中，不在初始噪声中。

### 8.1 MSE 学到的不是某次随机噪声的精确值

假设只有两个真实动作 $A_0=-1$ 或 $+1$，概率各 50%，条件相同。

当 $\bar\alpha_k=0.01$、观察到 $A_k=0.2$：

$$A_k=0.1A_0+\sqrt{0.99}\epsilon$$

如果原始动作是 +1，$\epsilon\approx0.1005$；如果是 -1，$\epsilon\approx0.3015$。相同输入可能对应不同真实标签。

MSE 的理想最优预测是条件期望：

$$\boxed{\epsilon_\theta^*(x,k,C)=\mathbb E[\epsilon\mid X_k=x,k,C]}$$

因此，由噪声预测直接换算的 $\hat A_0$ 也等于理想的条件期望 $\mathbb E[A_0\mid X_k,C]$。在极高噪声时，这个值可能接近 0，虽然 0 根本不是合法动作。

### 8.2 Score 与噪声预测的关系

记 $a=\sqrt{\bar\alpha_k}$，$b=\sqrt{1-\bar\alpha_k}$，则：

$$q_k(x\mid A_0)=\mathcal N(aA_0,b^2I)$$

单个高斯条件分布的对数密度梯度：

$$\nabla_x\log q_k(x\mid A_0)=-\frac{x-aA_0}{b^2}=-\frac{\epsilon}{b}$$

对未知真实动作按后验概率进行平均，可得：

$$\boxed{s_k(x,C)=\nabla_x\log p_k(x\mid C)=-\frac{\mathbb E[\epsilon\mid x,k,C]}{\sqrt{1-\bar\alpha_k}}}$$

这就是为什么训练噪声预测网络，可以间接学到概率分布的 Score。

Score 描述当前噪声水平下的对数密度梯度，不是最终干净分布的固定梯度。反向扩散还有时间相关漂移、缩放以及可能的随机项；它不是简单地寻找概率最大的动作。

### 8.3 两个模式如何从噪声中逐渐分化？

对于 -1 和 +1 等概率的玩具数据，正向扩散的边缘分布为：

$$p_k(x)=\tfrac12\mathcal N(x;-a,b^2)+\tfrac12\mathcal N(x;a,b^2)$$

噪声程度很高时两个高斯几乎重合；噪声降低时两个峰逐渐分开。反向采样就是反转这一分布变化。

后验概率和条件均值可精确计算：

$$P(A_0=1\mid x,k)=\frac{1}{1+\exp(-2ax/b^2)}$$

$$\mathbb E[A_0\mid x,k]=\tanh(ax/b^2)$$

$$\mathbb E[\epsilon\mid x,k]=\frac{x-a\tanh(ax/b^2)}{b}$$

运行大量独立采样，理想情况下约一半落到左侧模式、一半落到右侧模式。一次推理得到的是一个样本，不是完整分布，也不是两个动作的平均值。

同一初始噪声配合不同条件（例如杯子在左或右），模型会使用不同条件下的 Score/反向核，从而生成不同轨迹。

---

## 9. 图像生成：Pixel Diffusion 与 Latent Diffusion

### 9.1 Pixel Diffusion

一张 512×512 RGB 图像就是 $X_0\in\mathbb R^{512\times512\times3}$，共有 786432 个数值。训练时通常先进行归一化。

图像扩散的数学公式与机器人动作完全一样：

$$X_k=\sqrt{\bar\alpha_k}X_0+\sqrt{1-\bar\alpha_k}\epsilon$$

区别只是训练数据从动作序列变成图片，条件从视觉语言状态变成文字描述等。

文生图数据集为图文配对 $(X_0,L)$。文本编码器输出 $C$，去噪网络输入带噪图像 $X_k$、时间 k 和文本特征 C，预测噪声并计算 MSE。推理时由随机图像噪声开始，逐步反向采样。

### 9.2 为什么要使用 Latent Diffusion？

直接在像素空间中反复运行去噪网络，计算量较大。Stable Diffusion 等模型使用预训练图像自编码器将图像压缩到潜空间，在潜空间中完成扩散生成，最后再解码为 RGB。

以 Stable Diffusion 1.x 的典型配置为例：

| 数据 | 形状（HWC） | 数值数量 |
|---|---|---:|
| RGB 图像 | 512×512×3 | 786432 |
| 图像 Latent | 64×64×4 | 16384 |

Latent 的数值数量只有原来的 1/48，但不代表整体模型计算量也恰好减少 48 倍。

### 9.3 VAE 是什么？

VAE = Variational Autoencoder（变分自编码器）。主要包含 Encoder 和 Decoder：

$$q_\psi(z\mid X)=\mathcal N(\mu_\psi(X),\operatorname{diag}(\sigma_\psi(X)^2))$$

通过重参数化采样：

$$z=\mu_\psi(X)+\sigma_\psi(X)\odot\xi,\quad \xi\sim\mathcal N(0,I)$$

$$\hat X=D_\omega(z)$$

基本训练目标为重建损失和 KL 正则：

$$\mathcal L_{\mathrm{VAE}}=\mathcal L_{\mathrm{recon}}+\lambda D_{\mathrm{KL}}(q_\psi(z\mid X)\|p(z))$$

实际图像自编码器还可能采用感知损失、对抗损失等。训练完成后可以冻结 Encoder、Decoder，为扩散模型提供数据表示。

> [!note]
> Latent 不是简单缩小的 RGB 图片；4 个通道也不是 RGBA。它是网络学习到的空间特征表示。VAE 重建可能损失部分细节，通常不是无损压缩。

### 9.4 在潜空间进行扩散

令 $Z_0=s\cdot E(X_0)$，其中 s 是模型配置中的 Latent 缩放因子，E 表示编码与相应采样过程。

$$Z_k=\sqrt{\bar\alpha_k}Z_0+\sqrt{1-\bar\alpha_k}\epsilon$$

$$\hat\epsilon=\epsilon_\theta(Z_k,k,C)$$

$$\mathcal L=\|\epsilon-\hat\epsilon\|^2$$

无需每次把带噪 Latent 解码为图片后计算像素 Loss。标准噪声预测训练直接在 Latent 空间进行。

```mermaid
flowchart TD
    I[真实 RGB 图像] --> E[VAE Encoder 通常冻结]
    E --> Z[干净图像 Latent]
    Z --> N[随机加噪]
    T[对应文字] --> C[Text Encoder 通常冻结]
    C --> U[U-Net 或 DiT]
    N --> U
    U --> P[预测噪声]
    P --> L[MSE Loss]
    L -.更新参数.-> U
```

### 9.5 文生图完整推理

推理没有真实图片输入，因此不需要 VAE Encoder。流程为：

```mermaid
flowchart TD
    P[Prompt] --> C[Text Encoder]
    N[随机 Latent] --> U[去噪网络]
    C --> U
    U --> S[Scheduler 更新 Latent]
    S --> J{采样结束?}
    J -->|否| U
    J -->|是| Z[干净 Latent]
    Z --> D[VAE Decoder]
    D --> I[最终 RGB 图像]
```

伪代码（省略 CFG、采样器特定的输入缩放、设备和接口细节）：

```python
condition = text_encoder(prompt)
scheduler.set_timesteps(30)
z = torch.randn(1, 4, 64, 64, device=device)
z = z * scheduler.init_noise_sigma
with torch.no_grad():
    for k in scheduler.timesteps:
        z_in = scheduler.scale_model_input(z, k)
        pred_noise = unet(z_in, k, condition)
        z = scheduler.step(pred_noise, k, z).prev_sample
    image = vae.decode(z / scaling_factor)
```

同一 Prompt、不同随机 Seed 可以生成不同构图，因为模型学习的是条件分布而非固定映射。若模型、Seed、采样器、步数、CFG、计算环境等都固定，通常能复现结果，但仍受计算确定性的影响。

模型能组合训练数据中学习到的语义与视觉规律，例如生成戴墨镜、坐在月球上的猫，不需要数据库里恰好存在这张照片。然而模型也可能记忆训练图片、产生结构或物理错误，并不意味着其拥有完整物理世界知识。

---

## 10. CLIP、Transformer 与文本条件

### 10.1 CLIP 是固定编码吗？

**CLIP 是可训练的神经网络；冻结只是某个训练阶段的策略，不是网络架构的属性。**

| 模块 | 参数性质 |
|---|---|
| Tokenizer | 通常固定的词表及切词规则 |
| Token Embedding | 可训练的向量查找表 |
| Transformer | Attention、MLP 等均包含可训练参数 |
| 冻结的预训练 CLIP | 参数已学得，但当前阶段不更新 |

冻结后，不同文本仍产生不同特征。同一个模型、相同输入在确定性推理下得到相同输出。

### 10.2 CLIP 的预训练

CLIP = Contrastive Language–Image Pre-training。包括 Image Encoder 和 Text Encoder。

假设一个 batch 有 B 对图文样本。分别得到归一化图像特征 $u_i$ 和文本特征 $v_j$，构造相似度矩阵：

$$S_{ij}=\frac{u_i^Tv_j}{\tau}$$

$\tau$ 是温度参数。对角线是真实匹配的图文，非对角线通常作为 batch 内负样本。

$$\mathcal L_{\mathrm{CLIP}}=\tfrac12\left(\mathrm{CE}(S,\mathrm{arange}(B))+\mathrm{CE}(S^T,\mathrm{arange}(B))\right)$$

通过双向对比学习，图文正确匹配的相似度提高，错误匹配的相似度降低。预训练时两个编码器通常都更新。

### 10.3 Stable Diffusion 为什么使用冻结的 CLIP？

经典 Stable Diffusion 1.x 使用已经预训练好的 CLIP Text Encoder，通常冻结文本编码器和 VAE，主要更新 U-Net。

CLIP 预训练已经学习了大量视觉与语言之间的语义关系，冻结可以减少训练成本、降低语义遗忘风险。不过也可以通过全量训练或 LoRA 微调文本编码器。不能推断所有文生图模型都冻结所有条件编码器。

典型 SD 1.x 文本条件形状（忽略 batch）是 77×768。这里的 77 是最大 Token 序列长度（含填充等），768 是特征维度，并非一个汉字对应一个 Token。

### 10.4 Cross-Attention 如何引导图像生成？

文本编码后得到 $C$，去噪网络内部的图像特征为 $F$。一种典型 Cross-Attention 写法是：

$$Q=FW_Q,\quad K=CW_K,\quad V=CW_V$$

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

图像空间位置作为 Query，文本特征作为 Key/Value。不同图像位置可以关注不同语义 Token，如猫、墨镜、月球表面。空间布局由网络在生成中形成，不需要预先知道猫或墨镜的位置。

通过噪声预测 Loss，网络学习如何让不同文字条件对应不同的生成分布。也有模型采用联合注意力、AdaLN、条件注入等方法，而不完全使用上述 U-Net Cross-Attention 结构。

---

## 11. CFG：为什么需要无条件预测？

CFG = Classifier-Free Guidance（无分类器引导）。不是让模型第一次获得理解 Prompt 的能力，而是增强条件对生成过程的作用。

### 11.1 训练方式

在训练中随机丢弃一部分条件（例如 10%，仅是示例），用空文本/空条件代替。于是同一个网络可输出：

$$\epsilon_c=\epsilon_\theta(X_k,k,C)$$

$$\epsilon_u=\epsilon_\theta(X_k,k,\varnothing)$$

有条件分支学习给定文字的图像分布，无条件分支学习一般图像分布。训练时通常每个样本随机选择是否保留条件；推理时才同时计算两种预测。

### 11.2 CFG 的公式及含义

$$\boxed{\epsilon_{\mathrm{CFG}}=\epsilon_u+w(\epsilon_c-\epsilon_u)}$$

等价地写成：

$$\epsilon_{\mathrm{CFG}}=\epsilon_c+(w-1)(\epsilon_c-\epsilon_u)$$

这第二种写法更容易理解：**普通条件预测 + 额外的条件引导**。

无条件分支并不是要削弱文字效果，而是用它作为基准，提取加入文字条件后预测发生的变化，再放大这个变化。

假设单个噪声维度 $\epsilon_u=0.3$，$\epsilon_c=0.5$：

| CFG Scale w | 结果 | 含义 |
|---:|---:|---|
| 0 | 0.3 | 无条件生成 |
| 0.5 | 0.4 | 条件作用减弱 |
| 1 | 0.5 | 直接采用有条件预测 |
| 3 | 0.9 | 放大条件影响 |
| 7 | 1.7 | 更强外推 |

> [!question] 为什么不直接只用符合 Prompt 的预测？
> 完全可以，那就是这里的 w=1。无需真的运行无条件分支。CFG 的额外价值在于 w>1 时放大条件贡献，改善模型生成的语义符合度，而非把两张图混合在一起。

这里采用 Diffusers 等常见的 CFG 参数化；部分论文把额外引导系数定义为 w，因此其 w=0 对应普通条件预测，需注意符号约定。

### 11.3 从贝叶斯公式推导 CFG 的理论含义

令：

$$s_u(x)=\nabla_x\log p_k(x),\quad s_c(x)=\nabla_x\log p_k(x\mid C)$$

根据贝叶斯公式：

$$p_k(x\mid C)=\frac{p_k(C\mid x)p_k(x)}{p(C)}$$

取对数后对 x 求梯度：

$$s_c(x)=s_u(x)+\nabla_x\log p_k(C\mid x)$$

$$\boxed{s_c-s_u=\nabla_x\log p_k(C\mid x)}$$

结合噪声预测与 Score 的线性关系，可得：

$$\boxed{s_{\mathrm{CFG}}=s_u+w\nabla_x\log p_k(C\mid x)}$$

含义：保留图像本身的统计规律，同时强化满足 Prompt 的局部概率梯度。

在每个固定噪声时刻，其组合 Score 可对应未归一化密度 $p_k(x)p_k(C\mid x)^w$。但一般不能据此断言整条 guided 采样轨迹严格等价于从某个简单的最终幂次分布采样。

### 11.4 为什么 CFG 不能无限增大？

CFG 是生成偏好的调整，而不是提高网络本身的智能。过强引导可能降低多样性、过饱和、引入不自然结构或放大模型误差。具体合适范围取决于模型与采样器，不能把某个数值当作统一最优参数。

### 11.5 CFG 推理伪代码

```python
for k in scheduler.timesteps:
    x_in = scheduler.scale_model_input(x, k)
    eps_u = denoiser(x_in, k, empty_condition)
    eps_c = denoiser(x_in, k, text_condition)
    eps_guided = eps_u + cfg_scale * (eps_c - eps_u)
    x = scheduler.step(eps_guided, k, x).prev_sample
```

工程中可将两种条件拼成 batch，一次调用模型处理，但仍需承担相应计算。部分现代模型使用 guidance distillation 等机制减少调用次数。负向 Prompt 可以替代空文本作为基准，此时不再是严格的无条件概率分布。

---

## 12. Flow Matching：从零理解流匹配

### 12.1 Flow 是什么？

Flow Matching 希望学习一个时间依赖的向量场，让样本从一个简单概率分布（例如标准高斯）移动到复杂的数据分布。

$$\frac{dX_t}{dt}=v_\theta(X_t,t,C)$$

这里 $v_\theta$ 告诉我们当前位置、当前生成时间下，样本应如何变化。它是数据生成空间中的速度，不是机器人真实关节速度，也不是物理世界时间。

### 12.2 时间方向约定

为方便阅读 π₀ / OpenPI 源码，本文统一使用：

- t=0：真实数据（干净动作）。
- t=1：纯噪声。
- 推理：从 t=1 反向积分到 t=0。

许多论文使用相反的约定（t=0 噪声、t=1 数据），此时训练速度标签的符号也反过来。两者等价，不能只改时间定义而不改速度符号。

### 12.3 线性概率路径

取真实动作 $A\sim p_{\mathrm{data}}(A\mid C)$，独立随机噪声 $\epsilon\sim\mathcal N(0,I)$。

定义：

$$\boxed{X_t=(1-t)A+t\epsilon,\quad t\in[0,1]}$$

给定一对 A、ε，这是一条直线。

假设 A=0.8、ε=-0.4：

$$X_t=0.8-1.2t$$

| t | 当前中间状态 |
|---:|---:|
| 0 | 0.8 |
| 0.25 | 0.5 |
| 0.5 | 0.2 |
| 0.6 | 0.08 |
| 0.75 | -0.1 |
| 1 | -0.4 |

Flow Matching 不要求必须用线性路径，也可用其他概率路径或数据与噪声之间的耦合方式。这里重点讲 π₀ 常用的线性独立配对实现。

### 12.4 真实训练标签从哪里来？

对人为定义的路径求导：

$$\frac{dX_t}{dt}=\frac{d[(1-t)A+t\epsilon]}{dt}$$

$$\boxed{u_t=\epsilon-A}$$

对于固定一对训练样本 A、ε，其速度标签在所有 t 都相同。

以上例：$u_t=-0.4-0.8=-1.2$。

这不是说模型推理中的速度一定恒定，因为推理时模型不知道这对样本的两个端点，学习的是整体分布的条件平均速度场。

---

## 13. Flow Matching：完整训练流程

### 13.1 每次训练的操作

1. 从数据集中取条件 C、真实未来动作 A（例如 H×D=50×7）。
2. 随机采样与 A 同形状的标准高斯噪声 ε。
3. 随机采样连续生成时间 t。
4. 通过线性插值得到 $X_t$。
5. 计算速度 Ground Truth $u_t=\epsilon-A$。
6. 将 $X_t,t,C$ 输入网络，得到 $v_\theta$。
7. 使用速度预测 MSE，反向传播更新可训练参数。

$$\boxed{\mathcal L_{\mathrm{FM}}=\mathbb E_{A,\epsilon,t,C}\left[\|v_\theta(X_t,t,C)-(\epsilon-A)\|^2\right]}$$

```mermaid
flowchart TD
    A[真实动作 A] --> X[构造 Xt]
    N[随机噪声 ε] --> X
    T[随机连续时间 t] --> X
    A --> U[真实速度 ε-A]
    N --> U
    C[观测条件特征 C] --> M[速度预测网络]
    T --> M
    X --> M
    M --> V[预测速度矩阵]
    U --> L[MSE]
    V --> L
    L -.反向传播.-> M
```

### 13.2 数值例子

A=0.8，ε=-0.4，t=0.6：

$$X_{0.6}=0.4\times0.8+0.6\times(-0.4)=0.08$$

真实速度为 -1.2。若网络输出 -0.9：

$$\mathcal L=(-0.9-(-1.2))^2=0.09$$

进行反向传播即可。不需要在训练中先执行 10 次 ODE 积分。

### 13.3 训练伪代码

```python
for batch in dataloader:
    actions = normalize(batch['actions'])  # [B, H, D]
    condition = encoder(batch['observation'])
    noise = torch.randn_like(actions)
    t = torch.rand(actions.shape[0], device=actions.device)
    t_broadcast = t[:, None, None]
    x_t = (1 - t_broadcast) * actions + t_broadcast * noise
    target_v = noise - actions
    pred_v = model(x_t, t, condition)
    loss = ((pred_v - target_v) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

时间采样可以采用 Uniform 或其他分布。π₀ 使用偏向高噪声的 Beta 时间采样，详见 [[#19. π₀ 的 Flow Matching 实现]]。

---

## 14. Flow Matching：完整推理流程

### 14.1 ODE 与欧拉积分

训练完成后，不再需要真实动作 A。初始化：

$$X_1\sim\mathcal N(0,I)$$

模型预测当前速度：

$$v_t=v_\theta(X_t,t,C)$$

求解常微分方程（ODE）：

$$\frac{dX_t}{dt}=v_\theta(X_t,t,C)$$

最简单的欧拉积分：

$$\boxed{X_{t+\Delta t}=X_t+\Delta t\cdot v_\theta(X_t,t,C)}$$

从 1 积分到 0，假设 N=10 次：

$$\Delta t=-\frac1N=-0.1$$

每次更新所有未来动作数值，而不是只生成下一帧动作。标准 ODE 采样在初始噪声给定后是确定性的，不需要像经典随机 DDPM 每一步额外加入高斯噪声。

### 14.2 数值积分例子

为了说明积分操作，假设初始噪声 -0.4，且模型每次完美预测固定速度 -1.2。

| 迭代 | t | 当前 X | v | 下一状态 |
|---:|---:|---:|---:|---:|
| 1 | 1.0 | -0.40 | -1.2 | -0.28 |
| 2 | 0.9 | -0.28 | -1.2 | -0.16 |
| 3 | 0.8 | -0.16 | -1.2 | -0.04 |
| 4 | 0.7 | -0.04 | -1.2 | 0.08 |
| 5 | 0.6 | 0.08 | -1.2 | 0.20 |
| 6 | 0.5 | 0.20 | -1.2 | 0.32 |
| 7 | 0.4 | 0.32 | -1.2 | 0.44 |
| 8 | 0.3 | 0.44 | -1.2 | 0.56 |
| 9 | 0.2 | 0.56 | -1.2 | 0.68 |
| 10 | 0.1 | 0.68 | -1.2 | 0.80 |

此例的恒定速度是假设，不是对真实模型行为的保证。真实模型每一步会根据新的 $X_t$ 与 t 重新计算速度。

### 14.3 推理代码

```python
condition = encode_current_observation()
x = torch.randn(1, H, D, device=device)
N = 10
dt = -1.0 / N
with torch.no_grad():
    for i in range(N):
        t = torch.full((x.shape[0],), 1.0 + i * dt, device=x.device)
        v = model(x, t, condition)
        x = x + dt * v
final_actions = denormalize(x)
```

整个推理过程中模型权重固定，不需要反向传播。变化的是生成状态 x。也可采用 Heun、Runge-Kutta 等 ODE 求解方法，但速度、精度和网络调用次数需要综合权衡。

---

## 15. Flow Matching 为什么不能直接一步生成？

训练标签为 $u=\epsilon-A$。看起来只要知道噪声 ε 与速度 u，就可以用 $A=\epsilon-u$ 一次得到动作。

问题在于：模型不知道与当前噪声配对的真实动作是什么。

### 15.1 同一输入可能对应多个训练标签

设条件 C 相同：

| 噪声 ε | 真实动作 A | 速度标签 |
|---:|---:|---:|
| -0.4 | 0.8 | -1.2 |
| -0.4 | -0.6 | 0.2 |
| 0.2 | 0.8 | -0.6 |
| 0.2 | -0.6 | 0.8 |

在 t=1，同一个 x=-0.4 对应两种速度标签。这只是用重复值说明统计歧义；连续噪声中恰好重复取值的概率为零，但条件不确定性依然存在。

MSE 最优网络学习的是：

$$\boxed{v^*(x,t,C)=\mathbb E[\epsilon-A\mid X_t=x,t,C]}$$

单条训练条件路径是直线，但大量路径可能交叉。网络学习的是边缘概率路径的整体向量场，而不是每条训练配对的速度。实际积分曲线不一定直。

### 15.2 数学推导：一步积分为什么得到均值？

对于独立采样的 A 和 ε，在 t=1：

$$X_1=\epsilon$$

$$v^*(X_1,1,C)=X_1-\mathbb E[A\mid C]$$

若一次欧拉积分令 $\Delta t=-1$：

$$\begin{aligned}
X_0&=X_1-v^*(X_1,1,C)\\
&=X_1-(X_1-\mathbb E[A\mid C])\\
&=\mathbb E[A\mid C]
\end{aligned}$$

也就是直接退化为条件均值。如果有效动作是 -1 和 +1，各占一半，那么一步欧拉会给出 0。

这不是说所有 Flow Matching 模型都不可能实现单步生成。经过重新耦合、rectification、蒸馏或其他针对少步生成设计的训练，可以学习不同的映射。上面的结论针对独立噪声配对、线性路径和理想 MSE 速度网络的一步端点欧拉积分。

---

## 16. 两种合法动作的数学实例

这一节与 [[#8. 纯噪声为什么能够生成真实数据？]] 对应。这里不是人为指定目标终点，而是直接求出理论速度场，从随机初值出发真正积分。

### 16.1 设定

$$P(A=-1)=P(A=1)=0.5,\qquad\epsilon\sim\mathcal N(0,1)$$

$$X_t=(1-t)A+t\epsilon$$

给定 A=±1：

$$X_t\mid A=1\sim\mathcal N(1-t,t^2)$$

$$X_t\mid A=-1\sim\mathcal N(-(1-t),t^2)$$

边缘密度是两个高斯的等权混合：

$$p_t(x)=\tfrac12\mathcal N(x;-(1-t),t^2)+\tfrac12\mathcal N(x;1-t,t^2)$$

当 t=1 时，两者都是标准高斯；随着 t→0，两个峰逐渐分化为 ±1 的点质量。

### 16.2 后验均值与理论速度场

通过贝叶斯公式：

$$P(A=1\mid X_t=x)=\frac1{1+\exp[-2(1-t)x/t^2]}$$

因此：

$$\mathbb E[A\mid X_t=x]=\tanh\left(\frac{(1-t)x}{t^2}\right)$$

由插值公式可得：

$$\epsilon-A=\frac{x-A}{t}$$

对 A 取条件期望：

$$\boxed{v^*(x,t)=\frac{x-\tanh((1-t)x/t^2)}{t}}$$

这个速度场完全由分布决定，不需要提前知道最终样本是 +1 还是 -1。

### 16.3 可直接运行的纯 Python 实验

```python
import math

def velocity(x, t):
    return (x - math.tanh((1 - t) * x / (t * t))) / t

def generate(noise, steps=20):
    x = noise
    dt = -1.0 / steps
    history = [(1.0, x)]
    for i in range(steps):
        t = 1.0 + i * dt  # 只在 t>0 时评估速度
        x = x + dt * velocity(x, t)
        history.append((max(0.0, t + dt), x))
    return x, history

for noise in [0.65, -0.65, 0.0]:
    for steps in [1, 10, 20, 50]:
        result, _ = generate(noise, steps)
        print(f'noise={noise:+.2f}, steps={steps:2d}, result={result:+.6f}')
```

建议观察：正初值经过足够多步趋向 +1，负初值趋向 -1，一步积分返回 0；恰好为 0 的初值会停在对称中心。由于连续高斯恰好取 0 的概率为零，并不与理想分布运输矛盾。离散目标在 t=0 是奇异的，有限步积分存在数值近似误差。

这一例子解释了为什么即使模型预测的是条件平均速度，反复积分仍然可以生成不同的合理模式，而不是永远输出均值。

---

## 17. Diffusion 与 Flow Matching 的统一数学视角

### 17.1 统一概率路径

两者都可以写成：

$$X_t=a(t)A+b(t)\epsilon$$

| 方法 | a(t) | b(t) |
|---|---|---|
| 典型 VP Diffusion（边缘路径） | $\sqrt{\bar\alpha(t)}$ | $\sqrt{1-\bar\alpha(t)}$ |
| 线性 Flow Matching | $1-t$ | $t$ |

VP Diffusion 常见性质是 $a^2+b^2=1$；线性 FM 则是 $a+b=1$。两者定义的是不同的概率路径。一般 FM 不局限于线性路径。

对统一路径求导：

$$u_t=a'(t)A+b'(t)\epsilon$$

可训练网络预测这个速度。因此扩散模型的边缘概率路径也可以用于 Flow Matching 的速度场回归。

### 17.2 噪声、Score 与速度场之间的转换

令 $m_\epsilon(x,t,C)=\mathbb E[\epsilon\mid x,t,C]$。

当 a、b 非零：

$$\mathbb E[A\mid x,t,C]=\frac{x-bm_\epsilon}{a}$$

代入速度条件期望：

$$\boxed{v^*(x,t,C)=\frac{a'}{a}x+\left(b'-\frac{a'b}{a}\right)m_\epsilon}$$

而对于高斯条件路径：

$$m_\epsilon=-b\nabla_x\log p_t(x\mid C)$$

所以速度场与 Score 之间有直接的数学关系。这些转换在系数为零的端点要使用适当极限或直接公式，不可直接除零。

### 17.3 Probability Flow ODE

连续时间扩散可写为随机微分方程（SDE）：

$$dX=f(X,t)dt+g(t)dW_t$$

其对应的概率流 ODE 为：

$$\boxed{\frac{dX}{dt}=f(X,t)-\frac12g(t)^2\nabla_X\log p_t(X\mid C)}$$

在适当条件下，它与原 SDE 具有相同的时间边缘概率分布，但不是同一条随机样本轨迹。反向积分这一 ODE 同样可以从噪声生成数据。

因此不能简单认为「Diffusion 必然随机、Flow Matching 必然直线」：Diffusion 可以确定性采样；FM 的学习后流场也可能弯曲。

### 17.4 Flow Matching 的连续性方程（进阶理解）

概率密度随向量场运输满足连续性方程：

$$\boxed{\partial_t p_t(x)+\nabla_x\cdot(p_t(x)v_t(x))=0}$$

当 $X_t=(1-t)A+t\epsilon$ 时，条件平均速度 $v_t(x)=\mathbb E[\epsilon-A\mid X_t=x]$ 就能描述其边缘分布的概率运输。

一种直观推导：取光滑测试函数 h(x)，

$$\frac{d}{dt}\mathbb E[h(X_t)]=\mathbb E[\nabla h(X_t)\cdot(\epsilon-A)]$$

利用条件期望，将右侧写成：

$$\mathbb E[\nabla h(X_t)\cdot v_t(X_t)]$$

这正是由速度场运输概率分布的弱形式。因而回归条件路径速度标签，可以学得边缘概率路径的速度场，而不必逐条复现训练配对。

### 17.5 对照表

| 维度 | 经典 DDPM ε-prediction | 线性 Flow Matching |
|---|---|---|
| 训练输入 | $\sqrt{\bar\alpha_k}A+\sqrt{1-\bar\alpha_k}\epsilon$ | $(1-t)A+t\epsilon$ |
| 时间 | 常见离散 k | 常见连续 t |
| 监督标签 | ε | ε−A |
| 训练 Loss | 噪声 MSE | 速度 MSE |
| 理想网络 | 噪声的条件期望 | 速度的条件期望 |
| 初始状态 | 标准高斯噪声（近似终端分布） | 标准高斯噪声 |
| 推理更新 | 反向扩散核 / 其他采样器 | ODE 积分 |
| 新随机量 | 经典 DDPM 通常每步加入 | 标准 ODE 无需 |
| 最终目标 | 目标条件分布 | 目标条件分布 |
| 是否必然更快 | 取决于实现 | 取决于实现 |

**两者不是完全不同的东西，也不能简单视为同一种训练算法。** Flow Matching 是一种学习概率流场的训练框架，可以采用扩散相关概率路径；这里的工程对比针对经典 DDPM 与线性 FM 的典型实现。

---

## 18. VLA 的网络架构与参数冻结策略

### 18.1 VLM 与 Action Expert 的分工

VLM Backbone 主要负责视觉语言理解；Action Expert 主要负责生成连续动作。以一个抽象的模块化模型为例：

$$C=f_\phi(I,L,q),\quad\hat\epsilon=g_\theta(A_k,k,C)$$

其中 $\phi$ 是 VLM 参数，$\theta$ 是动作专家参数。实际模型可能将机器人状态作为独立 Token 输入 Action Expert，也可能在各层注意力中交换特征，而不是只使用 VLM 最后一层特征。

以 Transformer 动作专家为例：

$$[H,D]\xrightarrow{\mathrm{Linear}}[H,d_{\mathrm{model}}]\xrightarrow{\mathrm{Transformer}}[H,d_{\mathrm{model}}]\xrightarrow{\mathrm{Linear}}[H,D]$$

每个动作时间步对应一个高维动作 Token，这里的 Token 是连续特征，不等于自回归模型中的离散词表 Token。时间步 k 或 t 可以通过 sinusoidal embedding、MLP、AdaLN 等方式注入。动作之间可使用双向注意力，因此一轮前向可联合修正整段动作。

### 18.2 为什么只用去噪 Loss 也能训练 VLM？

$$\mathcal L=\|\epsilon-g_\theta(A_k,k,f_\phi(I,L,q))\|^2$$

由链式法则：

$$\frac{\partial\mathcal L}{\partial\phi}=\frac{\partial\mathcal L}{\partial\hat\epsilon}\frac{\partial\hat\epsilon}{\partial C}\frac{\partial C}{\partial\phi}$$

只要梯度路径未被切断，VLM 参数也参与优化，那么动作 Loss 就能更新 VLM。不要求一定有独立的 VLM 监督标签。

### 18.3 四种常见训练策略

| 方案 | VLM | Action Expert | 特点 |
|---|---|---|---|
| 冻结特征编码器 | 不更新 | 更新 | 成本较低；特征未必适配机器人精细控制 |
| 联合训练 | 更新 | 更新 | 能适应动作任务；成本较高，可能发生知识遗忘 |
| LoRA 微调 | 原参数冻结，低秩适配参数更新 | 更新或按配置微调 | 在成本与任务适配之间折中 |
| Knowledge Insulation | 用独立训练信号更新 | 用连续动作 Loss 更新 | 隔离连续动作梯度，保留并改善 Backbone 表征 |

**冻结 VLM：**

```python
vlm.requires_grad_(False)
with torch.no_grad():
    C = vlm(observation)
pred = action_expert(x_t, t, C)
loss = mse(pred, target)
```

特征是否能提前缓存，取决于数据增强、观测是否固定以及特征是否随训练改变。

**联合训练：**

```python
C = vlm(observation)
pred = action_expert(x_t, t, C)
loss = mse(pred, target)
# optimizer 包含两者的可训练参数
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

普通 VLM 即使能识别杯子，也未必准确表达夹爪相对位置、杯把朝向、几何尺度等控制相关信息。动作训练可以使这些表征更适合机器人任务。

### 18.4 LoRA 参数量实例

$$W'=W+BA$$

实际 LoRA 通常还有 $\alpha_{\mathrm{LoRA}}/r$ 的缩放因子。以 $W\in\mathbb R^{4096\times4096}$、rank=16 为例：

- 全量权重：4096² = 16777216 个参数。
- 低秩适配：4096×16 + 16×4096 = 131072 个参数。
- 可训练参数减少约 99.22%（仅该层，不代表整体显存或计算量同比减少）。

### 18.5 Knowledge Insulation（知识隔离）

核心思想是：VLM 不必完全冻结，而是阻断连续动作专家的训练梯度对 VLM 的干扰，同时用离散动作 Token、语言或视觉语言任务训练 Backbone。

```mermaid
flowchart TD
    O[图像、语言、状态] --> V[VLM Backbone]
    V --> D[离散动作或语言预测]
    D --> CE[Cross Entropy]
    CE -.更新 VLM.-> V
    V --> S[Stop Gradient]
    S --> E[Action Expert]
    X[带噪动作与生成时间] --> E
    E --> FM[Flow Matching Loss]
    FM -.更新 Action Expert.-> E
```

简化伪代码：

```python
C, token_logits = vlm(observation)
loss_vlm = cross_entropy(token_logits, discrete_action_tokens)
velocity = action_expert(x_t, t, C.detach())
loss_expert = mse(velocity, target_velocity)
loss = loss_vlm + loss_expert
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`detach()` 不改变前向特征的数值，只阻断该分支的反向梯度。实际 Knowledge Insulation 实现还涉及各层注意力的梯度路由、任务数据混合、损失掩码等，不能仅凭这段伪代码复现论文。

### 18.6 代表性模型的技术路线

| 模型 | 生成方式 | 特征编码训练示例 |
|---|---|---|
| RT-2 | 自回归离散动作 Token | 视觉语言与机器人数据共同训练的路线 |
| 原版 OpenVLA | 自回归离散动作 Token | 预训练 VLM 微调；有多种冻结/LoRA 配置 |
| Diffusion Policy | Diffusion | 典型视觉编码器与动作网络端到端训练；严格说它是视觉运动策略，不一定是 VLA |
| RDT-1B | Diffusion Transformer | 使用预训练视觉、语言编码器的路线 |
| π₀ | Flow Matching | VLM 与 Action Expert 的联合训练路线，开源框架支持不同微调配置 |
| π₀-FAST | 自回归压缩动作 Token | 使用 FAST 动作 Tokenizer 的 VLA 路线 |
| π₀.5 / Knowledge Insulation 相关研究 | Flow Matching，可结合离散动作辅助训练 | 具体是否隔离梯度依对应论文和训练配置而定 |
| GR00T N1 | Flow Matching 动作生成 | 视觉语言表征与动作专家结合 |

表格用于区分代表性架构，不是截至某日的全部 VLA 模型排行榜。后续版本、不同训练阶段及微调配置可能改变模块训练策略，不能从一个模型的生成范式直接推断 Backbone 是否冻结。

---

## 19. π₀ 的 Flow Matching 实现

π₀ 是理解连续动作 VLA 的典型例子。原版使用 PaliGemma 视觉语言 Backbone 与较小的 Action Expert，并在共享注意力计算中传递上下文信息。

原版 π₀ 典型动作预测长度为 50，动作维度因机器人及模型配置而异。OpenPI 公共实现可能使用统一的动作维度和 padding，因此本文的 50×7 始终只是教学示例。

### 19.1 训练时间采样

OpenPI 原版 π₀ 实现的核心逻辑可概括为：

```python
# B 为 batch size
noise = sample_normal(shape=actions.shape)
time = sample_beta(1.5, 1.0, shape=(B,)) * 0.999 + 0.001
x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
u_t = noise - actions
v_t = action_expert(observation, x_t, time)
loss = ((v_t - u_t) ** 2).mean()
```

这里的 Beta(1.5,1) 是一个连续概率分布，用来采样生成时间 t。因为它的密度随 t 增大而增加，在本文的时间定义下偏向高噪声训练样本。

> [!warning]
> Flow Matching 的 Beta 时间采样分布与 DDPM 中的噪声调度 $\beta_k$ 不是同一个概念。

### 19.2 推理

OpenPI 的典型实现默认使用 10 次 Euler 积分（可配置），`dt = -1.0 / num_steps`，从 t=1 开始：

```python
x_t = sample_normal(shape=(B, action_horizon, action_dim))
dt = -1.0 / num_steps
for i in range(num_steps):
    time = 1.0 + i * dt
    v_t = action_expert(observation, x_t, time)
    x_t = x_t + dt * v_t
return x_t
```

视觉语言前缀可利用 KV Cache 保存，避免每一次动作生成都重新计算全部固定条件。Action Expert 仍需要反复根据新动作和时间更新输出。原版 π₀ 的实际注意力结构并不等于一个简单的两层串行网络，上面仅展示 FM 算法核心。

源码入口：[Physical-Intelligence/openpi — pi0.py](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)。源码主分支可能随版本改变，使用时请核对实际 commit 与配置。

---

## 20. 机器人部署：生成时间与物理时间

这是学习 VLA 时必须分开的两套时间轴。

| 时间 | 含义 | 示例 |
|---|---|---|
| 生成时间 k/t | Diffusion 或 FM 的内部生成迭代 | 10 次网络前向 + 更新 |
| 物理时间 n | 机器人实际执行动作的控制时间步 | 50 Hz，50 帧对应 1 秒 |
| 执行窗口 E | 每次生成后实际执行多少个动作 | 20 帧，对应 0.4 秒 |

每一次生成迭代会更新未来 H 帧的全部动作，而不是让机器人先执行一帧噪声动作。最终生成完成、反归一化并通过必要安全检查后才交给控制器。

### 20.1 Receding Horizon Control（滚动时域控制）

```mermaid
flowchart TD
    O[获取最新图像、语言和机器人状态] --> E[条件编码]
    E --> N[初始化随机动作矩阵]
    N --> G[生成完整 H 帧 Action Chunk]
    G --> S[反归一化、坐标转换和安全检查]
    S --> C[底层控制器执行前 E 帧]
    C --> O
```

例如 H=50、控制频率 50 Hz、E=20：每轮执行 0.4 秒；若忽略推理、通信和调度延迟，重规划频率为 2.5 Hz。

实际系统可以使用异步推理、预测重叠、动作融合或实时动作块衔接减少等待与接缝。不能直接把 50 Hz 控制频率等同于 VLA 模型每秒完整生成 50 次动作块。

执行窗口越短，反馈通常越及时，但规划频率及推理负载越高；窗口越长，开环执行时间越长，可能更难应对环境变化。需结合任务、动作延迟与安全需求选择。

### 20.2 三类模块在真实系统中的职责

| 模块 | 职责 |
|---|---|
| VLA / Planner | 根据语义与观测生成未来参考动作或轨迹 |
| Tracker / MPC / Low-level Controller | 将参考目标转换为真实控制命令，补偿状态偏差 |
| 机器人安全层 | 限幅、速度/加速度/力约束、碰撞检查、异常处理等 |

VLA 并不总是输出一条需要独立 Tracker 的参考轨迹；有些直接输出控制目标或关节命令，仍需要相应的硬件控制与安全机制。

---

## 21. 与轨迹优化、MPC、Tracker 及 Cost Model 的关系

### 21.1 生成模型和数值优化有什么相似与区别？

传统梯度下降：

$$X_{n+1}=X_n-\eta\nabla_XJ(X_n)$$

对于 $J(X)=\tfrac12\|r(X)\|^2$，Gauss-Newton 的更新（假设矩阵可逆）：

$$X_{n+1}=X_n-(J_r^TJ_r)^{-1}J_r^Tr$$

实际实现常解线性方程，并使用阻尼或伪逆，而非显式计算逆矩阵。

Diffusion 反向采样：

$$X_{k-1}=\mu_\theta(X_k,k,C)+\sigma_kz$$

Flow Matching 欧拉积分：

$$X_{t+\Delta t}=X_t+\Delta t\cdot v_\theta(X_t,t,C)$$

| 方法 | 更新方向来源 | 目的 |
|---|---|---|
| 梯度下降 | 显式代价的一阶导 | 降低目标代价 |
| Gauss-Newton | 残差 Jacobian、近似 Hessian | 最小化非线性最小二乘 |
| Diffusion | 学习到的噪声或 Score、采样器 | 从目标分布生成样本 |
| Flow Matching | 学习到的时间依赖速度场 | 转换概率分布 |

生成式 Planner 可以理解为从示范或优化器轨迹中学习一个分布，而不是运行某个固定代价函数的最小化算法。Flow Matching 的向量场一般也不必是某个标量代价的梯度。

### 21.2 与 DiPLO、UMI-on-Air 相关的概念联系

- DiPLO：可从高层生成式 Planner 与低层 RL Tracker 的分工角度理解。生成轨迹是否符合任务，与真实机器人能否稳定跟踪，是两个相关但不同的问题。
- UMI-on-Air：可从生成策略与底层控制器信息交互、引导生成的角度理解。CFG 与控制代价 guidance 都涉及修改生成方向，但数学实现与优化目标并不等同。
- 本节只说明概念联系，并不是上述论文具体算法的复现，也不声称下述研究设想已经由这些论文验证。

### 21.3 研究方向：用 Tracker 内部表征降低 Cost Model 校准成本

假设在同一观测与任务下，从不同噪声种子生成多个动作候选。

| 候选轨迹 | 是否满足任务语义 | 预测跟踪误差（虚构示例） |
|---|---|---:|
| A1 | 是 | 15 mm |
| A2 | 是 | 8 mm |
| A3 | 是 | 22 mm |
| A4 | 是 | 4 mm |

如果 Cost Model 能利用 Tracker 的内部表征，在执行前预测真实跟踪代价，就可以优先筛选 A4，而不必真实执行每条候选轨迹。

```mermaid
flowchart TD
    O[当前观测与任务] --> P[生成式 Planner]
    P --> A[多个候选动作轨迹]
    A --> J[代价模型评分与筛选]
    H[Tracker 内部表征] --> J
    J --> T[选择候选并交给 Tracker 或 MPC]
    T --> R[真实机器人执行]
    R --> O
    T -.提供内部表征.-> H
```

如果未来进一步尝试可微引导，一个概念性的更新式可以写成：

$$X_{t+\Delta t}=X_t+\Delta t\,v_\theta(X_t,t,C)-\eta\nabla_XJ_\phi(X_t,t,C)$$

其中 η>0 是每次更新的引导强度，额外项直接朝降低代价方向更新。若把引导写成连续 ODE 速度项，要考虑本文 $\Delta t<0$ 的反向时间约定，避免梯度符号弄反；也应考虑引导强度随步长缩放。

难点：

- Cost Model 是只在干净轨迹上训练，还是在带噪轨迹上也有可靠预测？可以探索由当前生成状态估计干净轨迹，再在干净估计上评估代价。
- Tracker 隐状态是否足以预测未来跟踪误差？是否需要包含候选参考轨迹、机器人当前状态等额外变量？
- 评分与梯度的准确性不是一回事，尤其是分布外候选上的梯度可能无效。
- 多候选筛选、每步引导的延迟与原始生成质量需要进行消融对比。
- 降低跟踪误差不等于完成任务或保证动力学安全，需共同评估任务成功率、约束违反等指标。

可先验证候选轨迹筛选的有效性，再决定是否进一步研究生成过程引导。若当前采用不同训练样本数下的 Ridge 回归或其他轻量模型，可以进一步比较数据效率、预测误差、候选选择 Gain/Regret 与真实闭环执行效果。

这是研究设想，不是 π₀ 的原生功能，也不是对创新性的结论；是否已有同类工作需通过独立文献调研确认。

---

## 22. 图像、视频、世界模型与 VLA 的统一视角

| 任务 | 条件 | 生成对象 |
|---|---|---|
| 文生图 | 文字 | 图像像素或 Latent |
| 图生图 | 参考图、文字等 | 新图像或 Latent |
| 图像编辑 | 原图、文字、Mask 等 | 修改后的图像表示 |
| 文生视频 | 文字 | 时空视频表示 |
| 图生视频 | 初始图像、文字 | 未来视频 Latent |
| 动作条件世界模型 | 当前观测、动作等 | 未来状态、视频或 Latent |
| VLA | 视觉、语言、机器人状态 | 未来动作序列 |
| Diffusion Planner | 当前状态、任务目标 | 未来参考轨迹 |
| 联合视频动作模型 | 当前观测、任务条件等 | 视频动态与动作表示 |

```mermaid
flowchart TD
    C[文字 / 图像 / 状态 / 动作条件] --> E[条件编码]
    E --> G[Diffusion 或 Flow Matching]
    N[匹配形状的随机噪声] --> G
    G --> I[图像 Latent]
    G --> V[视频 Latent]
    G --> A[动作块 / 参考轨迹]
    I --> D[VAE Decoder]
    V --> VD[视频解码器]
    A --> T[机器人控制系统]
```

### 22.1 视频生成为什么通常使用 Video Latent？

视频可视为具有时间、高度、宽度、通道等维度的数据。若直接在所有 RGB 像素上生成，数据量会非常大。视频自编码器可以压缩空间与时间维度，再由时空网络学习跨帧关系。

如果把每帧完全独立生成，很难维持身份、动作、物体位置和光照的一致性。因此视频生成网络往往需要时序建模、时空注意力、历史条件或其他一致性约束。

### 22.2 World Model 与生成视频不是完全等价的概念

世界模型的核心能力是预测环境状态如何演化（可以显式以动作作为条件），并不要求一定生成 RGB 视频，也不要求一定使用 Diffusion。视频只是可能的状态表示之一。

DiT4DiT 等联合视频与动作建模方向，可以从「同一生成范式作用于不同数据对象」理解。但具体的联合建模架构与训练方式，需要回到对应论文核对，不能仅由本笔记的通用公式推断。

---

## 23. 高频疑问与易混淆概念

| 问题 | 答案 |
|---|---|
| Diffusion 和 Flow Matching 是不是一个东西？ | 目标相同，数学联系密切；典型训练标签和概率路径不同，不能简单等同。 |
| Diffusion 是一种网络架构吗？ | 不是；U-Net、Transformer 等可以作为去噪网络。 |
| DiT 是什么？ | Diffusion Transformer，用 Transformer 实现生成网络的架构思想。 |
| ᾱ 是超参数吗？ | 由预设 β 调度累乘得到，不是经典 DDPM 的可训练参数。 |
| DDPM 预测总噪声还是新增噪声？ | ε-prediction 预测当前相对干净样本的累计标准化噪声。 |
| 预测的是不是一次加进去的精确噪声？ | 训练标签是精确已知的噪声，MSE 最优网络预测的是条件期望，不是能精确反演每次随机采样。 |
| 为什么训练不需要逐步加噪？ | 有闭式公式，直接构造任意噪声时间步的样本。 |
| 为什么推理需要多步？ | 逐步改变概率分布，避免高噪声下直接预测的条件均值和误差放大；专门少步模型除外。 |
| 每一步使用同一个网络吗？ | 通常是同一个时间条件网络，输入和时间变化。 |
| 推理需要更新权重吗？ | 标准生成推理不需要，只更新当前生成状态。 |
| 纯噪声里含有原始图像或动作吗？ | 没有，生成规律来自学到的网络参数。 |
| 训练 1000 个扩散时间步等于推理 1000 次吗？ | 不等于，DDIM 等采样器可以减少调用次数。 |
| Flow Matching 的速度是机器人关节速度吗？ | 不是，是数据在生成空间相对于生成时间的变化速度。 |
| FM 训练标签恒定意味着推理直线吗？ | 不意味着，整体边缘速度场由大量不同配对共同决定。 |
| FM 一步积分为什么可能输出平均动作？ | 独立配对的线性 FM 在纯噪声端点，理想一步 Euler 会退化为条件均值。 |
| 自回归 VLA 一次输出 7 维动作吗？ | 原版 OpenVLA 通常逐维生成 7 个离散 Token；其他 Tokenizer 不一定如此。 |
| CLIP 是固定的文本编码算法吗？ | 不是，是可训练的图文对比模型；具体阶段可以加载预训练权重后冻结。 |
| VLM 冻结意味着输出固定吗？ | 不是，参数固定而输出随输入改变。 |
| 动作 Loss 可以更新 VLM 吗？ | 可以，前提是梯度路径和优化器允许。 |
| CFG 为什么使用无条件预测？ | 作为基准提取并放大文字条件带来的预测差异。 |
| 不使用无条件预测是否可以生成符合 Prompt 的图？ | 可以，本文定义下 CFG=1 就是普通条件生成。 |
| CFG 越大越好？ | 不是，过强引导可能损害多样性、图像质量及结构。 |
| Latent 是缩小的图片吗？ | 不是，是学习得到的空间特征表示。 |
| 图像 Latent 的 4 通道是 RGBA 吗？ | 不是。 |
| 文生图推理需要 VAE Encoder 吗？ | 纯文生图通常不需要；图生图或编辑可能需要。 |
| 生成模型天然保证动作可执行吗？ | 不保证，需要训练数据、控制器、安全机制和验证。 |
| Flow Matching 一定比 Diffusion 快吗？ | 不一定，比较需要控制网络、采样器、步数与任务质量。 |

---

## 24. 公式速查与复习路线

### 24.1 DDPM 公式卡片

$$\alpha_k=1-\beta_k,\qquad\bar\alpha_k=\prod_{i=1}^{k}\alpha_i$$

$$X_k=\sqrt{\bar\alpha_k}X_0+\sqrt{1-\bar\alpha_k}\epsilon$$

$$\mathcal L=\mathbb E\|\epsilon-\epsilon_\theta(X_k,k,C)\|^2$$

$$\hat X_0=\frac{X_k-\sqrt{1-\bar\alpha_k}\hat\epsilon}{\sqrt{\bar\alpha_k}}$$

$$\mu_k=\frac1{\sqrt{\alpha_k}}\left(X_k-\frac{\beta_k}{\sqrt{1-\bar\alpha_k}}\hat\epsilon_k\right)$$

$$X_{k-1}=\mu_k+\sigma_kz$$

$$s_k(x,C)=-\frac{\mathbb E[\epsilon\mid x,k,C]}{\sqrt{1-\bar\alpha_k}}$$

### 24.2 Flow Matching 公式卡片

本文时间约定：t=1 噪声，t=0 数据。

$$X_t=(1-t)A+t\epsilon$$

$$u_t=\epsilon-A$$

$$\mathcal L=\mathbb E\|v_\theta(X_t,t,C)-u_t\|^2$$

$$v^*(x,t,C)=\mathbb E[\epsilon-A\mid X_t=x,t,C]$$

$$\frac{dX_t}{dt}=v_\theta(X_t,t,C)$$

$$X_{t+\Delta t}=X_t+\Delta t\cdot v_\theta(X_t,t,C)$$

$$\Delta t=-1/N$$

### 24.3 CFG 公式卡片

$$\epsilon_{\mathrm{CFG}}=\epsilon_u+w(\epsilon_c-\epsilon_u)$$

$$s_c-s_u=\nabla_x\log p_t(C\mid x)$$

$$s_{\mathrm{CFG}}=s_u+w\nabla_x\log p_t(C\mid x)$$

### 24.4 建议复习路线

1. 先复习 [[#4. Diffusion：正向扩散与噪声调度]]，自己推导两步加噪和累计噪声公式。
2. 阅读 [[#6. Diffusion：完整推理与部署过程]]，明确神经网络与 Scheduler 的分工。
3. 阅读 [[#8. 纯噪声为什么能够生成真实数据？]]，理解 MSE 条件期望与 Score，解释为什么不是还原隐藏信号。
4. 复习 [[#9. 图像生成：Pixel Diffusion 与 Latent Diffusion]] 至 [[#11. CFG：为什么需要无条件预测？]]，理解 VAE、CLIP、Cross-Attention、CFG。
5. 从 [[#12. Flow Matching：从零理解流匹配]] 重新推导速度标签和欧拉积分。
6. 运行 [[#16. 两种合法动作的数学实例]] 的纯 Python 实验，比较一步与多步积分。
7. 结合 [[#17. Diffusion 与 Flow Matching 的统一数学视角]]，理解噪声、Score、速度场的数学关系。
8. 对照 OpenPI 源码阅读 [[#19. π₀ 的 Flow Matching 实现]]，最后联系 [[#21. 与轨迹优化、MPC、Tracker 及 Cost Model 的关系]]。

### 24.5 最值得记住的三句话

> [!summary]
> **Diffusion**：通过学习不同噪声程度下的概率分布信息，利用反向扩散从随机噪声中生成样本。
>
> **Flow Matching**：直接学习概率分布转换的向量场，通过 ODE 数值积分将噪声转换成目标数据。
>
> **CFG**：借助有条件和无条件预测之差，增强生成过程中的条件引导。

它们的关键不是在随机噪声中寻找隐藏的真实答案，而是将简单的概率分布转换为复杂的目标分布。真正的数据规律来自训练后的模型参数。

---

## 25. 论文与源码参考

以下是相关原始论文与官方项目的学习入口，便于后续阅读。本文是对当前对话的整理与公式补充，并未对所有仓库的当前版本进行重新实测，也不是最新模型综述。阅读源码时应记录版本或 commit。

### Diffusion 与采样

- [Denoising Diffusion Probabilistic Models — Ho et al., 2020](https://arxiv.org/abs/2006.11239)：DDPM、正向加噪、噪声预测目标、反向高斯核。
- [Denoising Diffusion Implicit Models — Song et al.](https://arxiv.org/abs/2010.02502)：DDIM 与较少步采样。
- [Score-Based Generative Modeling through Stochastic Differential Equations — Song et al.](https://arxiv.org/abs/2011.13456)：Score、SDE、Probability Flow ODE。
- [DPM-Solver — Lu et al.](https://arxiv.org/abs/2206.00927)：扩散模型快速求解器。

### Flow Matching

- [Flow Matching for Generative Modeling — Lipman et al.](https://arxiv.org/abs/2210.06280)：条件概率路径、向量场回归、连续归一化流。
- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)：线性路径、Rectified Flow、重新耦合与流场整直。

### 图像生成相关模块

- [Learning Transferable Visual Models From Natural Language Supervision — CLIP](https://arxiv.org/abs/2103.00020)：图文对比预训练。
- [Auto-Encoding Variational Bayes — VAE](https://arxiv.org/abs/1312.6114)：变分自编码器、重参数化与 KL 正则。
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)：Latent Diffusion 与条件生成。
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)：CFG。
- [Scalable Diffusion Models with Transformers — DiT](https://arxiv.org/abs/2212.09748)：Transformer 扩散架构。
- [Hugging Face Diffusers 文档](https://huggingface.co/docs/diffusers/index)：Scheduler、模型与推理 Pipeline。

### 机器人动作生成

- [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) · [官方代码](https://github.com/real-stanford/diffusion_policy)：动作扩散、动作块与滚动时域控制。
- [OpenVLA: An Open-Source Vision-Language-Action Model](https://arxiv.org/abs/2406.09246) · [官方代码](https://github.com/openvla/openvla)：离散动作 Token 与自回归 VLA。
- [π₀: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164) · [OpenPI 官方代码](https://github.com/Physical-Intelligence/openpi)：Flow Matching 动作专家。
- [FAST: Efficient Action Tokenization for Vision-Language-Action Models](https://arxiv.org/abs/2501.09747)：动作序列压缩与自回归生成。
- [Physical Intelligence Research](https://www.physicalintelligence.company/)：π 系列与 Knowledge Insulation 相关研究入口。

---

> [!note] 笔记范围与约定
> 本文完整整理了本对话中关于生成原理的核心解释，并额外补充 DDPM 后验均值来源、FM 连续性方程、统一噪声与速度关系等推导。为避免混淆，固定采用 DDPM 的数学下标 1…K 与 FM 的 t=1 噪声、t=0 数据的定义；Python 索引按 0…K−1 处理。原对话中的动态图没有以网页控件嵌入，而是转换为 Obsidian 可直接阅读的表格、Mermaid 和可运行示例。模型配置、动作维度与控制频率如未明确指定均为教学示例，不应当作全部模型的官方默认参数。所有机器人部署代码仅用于学习算法逻辑，不是经过硬件安全验证的控制程序。
