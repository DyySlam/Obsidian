---
title: "NVIDIA GR00T 与 SONIC：从 VLA、全身运动控制到动力学表征"
aliases:
  - GR00T 与 SONIC
  - SONIC G1 强化学习
date: 2026-12-10
tags:
  - Robotics
  - VLA
  - GR00T
  - SONIC
  - Reinforcement-Learning
  - PPO
  - Motion-Tracking
  - Flow-Matching
  - Representation-Learning
---

# NVIDIA GR00T 与 SONIC：完整学习与研究笔记

> [!abstract] 核心结论
> GR00T 主要解决“根据环境和任务生成什么动作”，SONIC 主要解决“如何在当前物理状态下稳定执行目标运动”。两者可以通过 64 维 Universal Motion Token 连接。SONIC 的主要贡献不是发明 PPO，而是将运动跟踪扩展为可泛化、可复用的运动控制基础模型，并训练出供多种上层接口使用的共享运动表征。

本文整理此前关于 GR00T、SONIC、Diffusion / Flow Matching、PPO、运动跟踪泛化及 Tracker 内部表征的连续讨论。以 SONIC 论文 v4 和 GR00T N1.7 + Unitree G1 SONIC 官方工作流为主；GR00T 2 单独讨论。数学推导、教学数值示例和研究建议不等同于官方实验结果。代码与模型配置随版本变化，应以具体 checkpoint 和仓库 commit 为准。

## 目录

1. [[#1. 整体技术体系与模型定位]]
2. [[#2. GR00T 的输入输出与网络结构]]
3. [[#3. GR00T 的训练数据与训练阶段]]
4. [[#4. Diffusion 与 Flow Matching 的多维加噪和损失]]
5. [[#5. SONIC 的定位、训练数据与运动跟踪]]
6. [[#6. SONIC 的网络结构与共享 Motion Token]]
7. [[#7. SONIC 的 Observation、Action 与 Reward]]
8. [[#8. PPO 完整训练流程与数值例子]]
9. [[#9. SONIC 的联合损失和 Dropout]]
10. [[#10. GR00T 如何学习 SONIC Motion Token]]
11. [[#11. GR00T 是否应该利用 SONIC 执行结果训练]]
12. [[#12. SONIC 和 GR00T 的真实部署]]
13. [[#13. SONIC 相对传统 G1 RL 的价值与实验]]
14. [[#14. 为什么小模型也有很高的未见运动成功率]]
15. [[#15. G1 动力学知识究竟在哪里]]
16. [[#16. 与 Tracker 代价模型研究的结合]]
17. [[#17. GR00T 2 与世界动作模型]]
18. [[#18. 易混概念与复习清单]]
19. [[#19. 论文、源码与阅读路线]]

# 1. 整体技术体系与模型定位

## 1.1 大脑、小脑与电机控制

```mermaid
flowchart TD
    O[相机图像 / 语言指令 / 机器人状态] --> S2[System 2 可选 高层任务推理]
    S2 --> S1[System 1 GR00T VLA 或 WAM]
    O --> S1
    S1 --> Z[未来运动 Token 与手指动作]
    Z --> S0[System 0 SONIC Control Decoder]
    P[本体感知与历史动作] --> S0
    S0 --> Q[29维身体关节控制目标]
    Q --> PD[PD 电机控制]
    PD --> G1[Unitree G1]
    G1 --> P
```

例如“走到桌子旁，拿起杯子”：高层理解任务和物体位置；GR00T 生成移动、伸手及抓取相关动作；SONIC 根据实时姿态、速度和参考运动协调全身，底层电机执行关节控制目标。SONIC 不直接理解语言，也不保证抓取任务成功；VLA 输出合理的运动意图也不意味着运动一定物理可行。

| 对比 | GR00T N1 系列 | SONIC |
|---|---|---|
| 定位 | Vision-Language-Action 模型 | 全身运动控制基础模型、Motion Tracker |
| 主要训练范式 | 模仿学习、生成式动作建模 | PPO + 辅助监督损失 |
| 条件输入 | 图像、语言、机器人状态 | 参考运动、本体感知历史 |
| 输出 | 未来动作序列 | 当前身体关节控制目标 |
| 时间尺度 | 较低频任务动作生成 | 高频闭环控制 |
| 部署 | GPU 推理服务或机载设备 | ONNX / TensorRT / C++ 控制循环 |

## 1.2 放到 AI 技术层级中

| 层级 | GR00T N1.7 | SONIC |
|---|---|---|
| 构建什么模型 | VLA | 运动跟踪控制策略 |
| 如何生成输出 | Flow Matching | 条件控制策略（训练时随机动作分布） |
| 网络架构 | VLM / Transformer / DiT | 多 Encoder、FSQ、MLP Decoder、Critic |
| 如何训练 | 示范数据上的生成式模仿学习 | PPO、重建、对齐、循环一致性 |

Diffusion 和 Flow Matching 是生成建模方法，Transformer、MLP 是网络结构，PPO 是策略优化算法。它们不在同一个概念层级。

# 2. GR00T 的输入输出与网络结构

## 2.1 到底是一帧还是多帧？

对 `UNITREE_G1_SONIC` 的 N1.7 官方默认数据配置，输入是当前单帧第一视角图像、当前单帧机器人状态、语言任务，输出当前起的 40 帧动作。来源：[官方 embodiment 配置](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/configs/data/embodiment_configs.py)。

| 模态 | delta_indices | 内容 |
|---|---|---|
| video | `[0]` | `ego_view` 第一视角图像 |
| state | `[0]` | 左右腿、腰、左右臂、左右手、projected gravity |
| language | `[0]` | 任务描述 |
| action | `0...39` | Motion Token、左右手关节动作 |

$$
A_{t:t+39}\sim p_\theta(A\mid I_t,S_t,L),\qquad A\in\mathbb R^{40\times78}.
$$

这里的采样符号强调生成策略可以从不同初始噪声产生不同的动作。Action 的 78 维是 G1 SONIC 的有效动作维度；模型内部可能使用统一的更高维 padding（N1.7 支持的最大状态/动作维度可达 132），不能把有效动作维度与内部 Tensor shape 混为一谈。

## 2.2 单帧为什么可以生成未来动作？

它不是只做物理状态外推，而是学习在给定图像、语言、状态条件下应当采取的行为。比如看到杯子，就可以根据示范经验生成接近、张手、抓取的序列。局限是单帧对物体速度、遮挡、任务历史等信息存在部分可观测性（POMDP）。当前位置相同但运动方向相反的两个球，很可能在单张图片中无法区分。

模型并非强制单帧。数据加载器支持历史索引，例如 `[-3,-2,-1,0]`。源码还存在 DROID 预训练配置 `[-15,0]`、多个相机视角的示例；这与某些官方文档“当前 N1.7 embodiment 不使用负索引”的表述存在范围或版本差异。不能由此断言任意已发布 checkpoint 都能直接接受多帧，实际需核对数据处理、训练配置及模型输入接口。

## 2.3 架构

```mermaid
flowchart TD
    I[图像] --> V[VLM 视觉语言骨干]
    L[语言] --> V
    S[机器人状态] --> E[State Encoder]
    V --> D[Action DiT]
    E --> D
    N[带噪动作矩阵 + Flow 时间] --> D
    D --> F[预测 Flow Velocity]
    F --> A[积分生成 Action Chunk]
```

N1.7 采用 Cosmos-Reason2-2B 系列视觉语言骨干与 Flow Matching Action DiT，整体约 3B 参数。VLM 提取环境和任务条件；State Encoder 处理本体状态；Action Head 对带噪动作序列预测速度场。不同 GR00T 代际的骨干、动作维度及训练数据不能混用。

# 3. GR00T 的训练数据与训练阶段

## 3.1 三种主要数据来源

| 来源 | 内容 | 价值与限制 |
|---|---|---|
| 真机遥操作 | 同步图像、语言、机器人状态、动作、时间戳、Episode | 动作标签直接有效，采集成本高 |
| 仿真/合成数据 | 仿真任务示范、场景变化、生成视频等 | 容易扩展，但需处理现实差距 |
| 人类第一视角视频 | 人类手部、手腕轨迹、物体交互 | 学习可迁移行为先验，但缺少机器人关节标签 |

人类视频如何用于机器人训练：早期 N1 探索 latent action 与逆动力学标签；N1.7 的 EgoScale 路线强调手腕位姿、手部动作等共享表征，并利用机器人数据适配目标本体。人和 G1 关节不同，但都可用末端位置变化 $\Delta p$、相对旋转 $\Delta R$ 等共同描述。不是所有人类视频都有直接的机器人控制标签。

## 3.2 训练样本构造

一次 10 秒、50 Hz 的示范约有 500 个时间点（忽略端点约定）。从中选择时间点 $t$，构造条件和未来标签：

$$
(I_t,L,S_t)\longrightarrow A^*=[a_t^*,a_{t+1}^*,\ldots,a_{t+H-1}^*].
$$

相邻样本的动作窗口可能高度重叠。训练/验证/测试应按 Episode 划分，避免相邻窗口泄漏。

## 3.3 训练阶段

- VLM 初始化：先具备视觉语言能力。
- Pre-training：学习跨任务、跨本体的行为和动作生成先验。
- Mid-training：部分版本进一步增强人类动作向机器人的迁移。
- Post-training / Fine-tuning：用目标机器人与目标任务的数据适配模型。

官方 G1 工作流建议从约 50–100 条示范开始尝试，并给出 4 GPU、20,000 steps、全局 batch size 32 的微调示例。这是入门工程配置，不是复杂任务达到指定成功率的保证。论文中的复杂真机任务往往需要更多示范。

# 4. Diffusion 与 Flow Matching 的多维加噪和损失

> [!important] 关键区别
> 加噪强度通常在同一个样本内共享；随机噪声数值在每个标量上独立采样。网络联合预测整个多维数据，损失通常逐标量计算后求平均。

## 4.1 Diffusion 的训练公式

标准 DDPM 前向扩散：

$$
\alpha_k=1-\beta_k,\qquad \bar\alpha_k=\prod_{i=1}^{k}\alpha_i.
$$

$$
X_k=\sqrt{\bar\alpha_k}X_0+\sqrt{1-\bar\alpha_k}\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

$\beta_k$ 是噪声调度器决定的超参数序列；$\bar\alpha_k$ 是由它导出的累计信号系数，不是单独任意选取的可训练权重。$\epsilon$ 是从干净数据到该加噪步的等效累计噪声，而非仅上一步的噪声增量。标准 epsilon-prediction 的监督目标就是该噪声。另有 $x_0$、v-prediction 等参数化，不能一概而论。

$$
\mathcal L_{\mathrm{DDPM}}=\mathbb E\left[\|\epsilon_\theta(X_k,k,c)-\epsilon\|^2\right].
$$

推理从纯噪声开始，在每个时间步重新预测噪声或等价目标，使用相应 scheduler 的反向更新逐步形成数据；不是每一步直接减去全部预测噪声。

## 4.2 Flow Matching 的训练公式

本文采用生成方向 $\tau=0$ 为噪声、$\tau=1$ 为数据的约定：

$$
X_\tau=(1-\tau)\epsilon+\tau A^*,\qquad \tau\in[0,1].
$$

对应直线路径的速度：

$$
u^*=\frac{dX_\tau}{d\tau}=A^*-\epsilon.
$$

模型预测条件速度场：

$$
\hat v=v_\theta(X_\tau,\tau,I,S,L).
$$

$$
\boxed{\mathcal L_{\mathrm{FM}}=\mathbb E\left[\|v_\theta(X_\tau,\tau,c)-(A^*-\epsilon)\|^2\right]}
$$

注意：这里的 velocity 是生成空间的概率流速度，不是关节的物理速度。每条训练插值路径的速度是常数，但不同路径交汇时目标可能不同；网络学习条件平均速度场，整体生成轨迹不必是直线。

推理时以 $X_0\sim\mathcal N(0,I)$ 初始化，通过 ODE 积分：

$$
\frac{dX_\tau}{d\tau}=v_\theta(X_\tau,\tau,c),\qquad X_1\sim p_\theta(A\mid c).
$$

Euler 示例：$X_{\tau+\Delta\tau}=X_\tau+\Delta\tau v_\theta(X_\tau,\tau,c)$。推理时没有真实动作标签；模型不是在恢复某个预先确定的示范，而是从所学分布中生成合理动作。

## 4.3 每个标量加噪幅度一样吗？

取一帧四维数据 $A=[0.2,0.5,0.8,-0.3]$，独立采样 $\epsilon=[0.31,-1.24,0.83,0.16]$。若 DDPM 的 $\bar\alpha=0.64$，则 $X=0.8A+0.6\epsilon$：

| 原数据 | 噪声采样值 | 噪声贡献 | 加噪结果 |
|---:|---:|---:|---:|
| 0.2 | 0.31 | 0.186 | 0.346 |
| 0.5 | -1.24 | -0.744 | -0.344 |
| 0.8 | 0.83 | 0.498 | 1.138 |
| -0.3 | 0.16 | 0.096 | -0.144 |

四个维度共享噪声标准差系数 0.6，但噪声数值不同。FM 也是同理：若 $\tau=0.7$，噪声系数为 0.3，数据系数为 0.7。

如果所有维度只加同一个随机数，数据只整体偏移，无法得到各向同性的多维高斯噪声。独立噪声用于破坏原有结构；神经网络在恢复时联合学习时序及维度相关性。也存在使用相关噪声或分维度噪声的特殊方法。

对 G1 有效动作矩阵 $40\times78$：每样本 3120 个独立噪声值，通常共享一个时间参数。若 batch size 为 32，则共有 99,840 个噪声标量、32 个时间参数。

```python
import torch
import torch.nn.functional as F

# 示意：真实数据应来自示范，以下随机数仅用于说明 shape。
actions = torch.randn(32, 40, 78)
noise = torch.randn_like(actions)
t = torch.rand(32, 1, 1)  # 教学用均匀采样，实际模型可能不同
noisy_actions = (1 - t) * noise + t * actions
target_velocity = actions - noise
```

相机图像 Diffusion 同理：512×512 RGB 像素空间有 786432 个标量；若 latent 为 4×64×64，则有 16384 个标量。训练前通常归一化动作维度，避免米、弧度、Token 等不同单位造成噪声尺度与损失权重失衡。

## 4.4 损失是不是对所有标量求平均？

标准 MSE 对 batch、时间维、动作维中的有效元素求平均。设 $B$ 为 batch size，$H$ 为动作帧数，$D$ 为有效动作维数：

$$
\mathcal L=\frac{1}{BHD}\sum_{b=1}^B\sum_{i=1}^H\sum_{j=1}^D(\hat v_{bij}-v^*_{bij})^2.
$$

DDPM 将 $v$ 换为预测与真实噪声即可。示例：六个误差为 $[0.1,-0.3,0.1,-0.2,-0.1,0.2]$，平方和为 0.20，因此 MSE 为 $0.20/6=0.03333$。

GR00T 跨本体训练时使用 Action Mask 排除 padding：

```python
error = (pred_velocity - target_velocity).square()
loss = (error * action_mask).sum() / (action_mask.sum() + 1e-6)
```

上述假设 mask 与误差具有对应的有效元素形状。若 mask 被广播，需要确认分母统计的是广播后的有效元素数。不同时间或动作维也可加权，例如：

$$
\mathcal L_w=\frac{\sum_{ij}w_j(\hat v_{ij}-v^*_{ij})^2}{H\sum_j w_j}.
$$

在所有维度误差尺度相同且等权时，64 维 Token 占有效维数约 82.05%，14 维手指占 17.95%；这只是数量占比，不是实际 loss 必然占比，更不是任务重要性。可研究任务/时间/动力学加权，但需实验证明。

逐标量损失不等于逐标量独立预测。Action DiT 可通过 Attention 和特征变换学习整段动作的时序与关节协同关系。

# 5. SONIC 的定位、训练数据与运动跟踪

## 5.1 为什么不能直接发送参考关节角度？

运动学可行不等于动力学可行。机器人不能只满足关节位置，还必须应对重力、惯性、接触、摩擦、执行器限制与扰动。参考动作要求抬左腿时，控制器可能需要提前改变右腿和腰部状态以转移重心。

SONIC 将各种技能统一为参考运动跟踪，而不是分别为走路、舞蹈、下蹲设计任务 Reward：

$$
a_t\sim\pi_\theta(a_t\mid s_t,g_t).
$$

$g_t$ 是参考运动命令，$s_t$ 是本体观测。参考轨迹不是最优关节控制的监督标签，而是环境中计算跟踪奖励的目标。Actor 通过试错学习如何跟踪。

## 5.2 数据如何准备？

SONIC 论文 v4 描述约 700 小时原始动作捕捉数据，经重定向、质量过滤得到约 611 小时训练运动，超过 1 亿帧（50 Hz），约 317,189 个动作片段，覆盖 33 个大类、8,447 个子类别。包含步行、表演、舞蹈、手势、运动及物体交互等。公开 BONES-SEED 是其中一部分（约 288 小时、14.2 万段），而非完整私有训练集。

```mermaid
flowchart LR
    H[人体动作捕捉] --> R[Retargeting 到 G1]
    R --> F[质量过滤与同步]
    F --> L[Motion Library]
    L --> P[PPO 参考运动目标]
    F --> A[三种命令形式配对]
    A --> AUX[重建 / 对齐 / 循环损失]
```

人体数据可包含根位置、根旋转、关节位置或 SMPL 参数。GMR / PyRoki 等重定向工具将人体运动映射到机器人形态，得到 G1 的根姿态、身体关节运动与速度等。重定向仍主要是运动学处理，不自动保证真实动力学可行。过滤过程会排除部分难以执行的运动。

## 5.3 为什么这种任务可以规模化？

每帧都有参考姿态、速度等密集的跟踪目标，不需要为每种技能重新设计任务奖励。新增运动数据可增加控制器遇到的重心转移、关节耦合和接触情况的多样性。论文也将其与 AMP/ASE 等对抗式模仿方法比较：动作分布越复杂，判别器反馈可能越难保持有效；直接运动跟踪具有较明确的逐帧监督信号。不过 SONIC 仍需要跟踪奖励设计、动作过滤和合适的仿真参数。

# 6. SONIC 的网络结构与共享 Motion Token

## 6.1 三个 Encoder 是否必须同时使用？

**部署时不需要。** 三种运动输入是替代接口，不是三个必选输入。任一接口都需要额外的 G1 实时本体状态才能进行闭环控制。

| 输入方式 | Encoder 输入 | 适用场景 |
|---|---|---|
| Robot | 多帧 G1 参考关节位置、速度等 | 动画播放、运动规划器输出 |
| Human | 人体 3D 关节/SMPL 运动表征 | 全身人体动捕、视频遥操作 |
| Hybrid | 当前头/手稀疏关键点 + 下身机器人参考运动 | 头显与双手控制、三点 VR 遥操作 |
| Direct token | 已生成的 64 维运动 Token | GR00T 或其他上层生成模型，跳过 Encoder |

人体动捕输入需适配 SONIC 约定的坐标系、旋转表示、骨骼定义、时间采样和单位；不是任意单目骨骼输出直接接上就能稳定驱动。VR 混合方式仍需要下身参考，其可由运动学 Planner 生成。

```mermaid
flowchart TD
    R[Robot Motion] --> ER[Robot Encoder]
    H[Human Motion] --> EH[Human Encoder]
    M[Hybrid Motion] --> EM[Hybrid Encoder]
    ER --> Q[FSQ 量化]
    EH --> Q
    EM --> Q
    Q --> Z[64维 Universal Motion Token]
    VLA[GR00T] --> Z
    Z --> CD[Control Decoder]
    S[本体感知与历史动作] --> CD
    CD --> A[29维关节控制目标]
    Z --> RD[Motion Decoder 训练辅助]
    RD --> RR[重建 Robot Motion]
```

部署时从前三个 Encoder 中选用一个路径，或直接输入 Token。Motion Decoder 用于训练辅助重建，并非控制必需模块。

## 6.2 FSQ（Finite Scalar Quantization）

每种输入 $g_i$ 经编码器 $E_i$ 和量化器 $Q$ 得到：

$$
z_r=Q(E_r(g_r)),\quad z_h=Q(E_h(g_h)),\quad z_m=Q(E_m(g_m)).
$$

同一段运动的不同输入方式应形成相近的共享表征。FSQ 将连续编码限制到有限离散级别；例如教学用级别 $[-1,-0.5,0,0.5,1]$，输入 $[0.13,0.87,-0.36,0.62]$ 可近似量化为 $[0,1,-0.5,0.5]$。这只是示意，不是 SONIC 实际量化级别。

由于 Round 几乎处处不可导，采用 Straight-Through Estimator (STE)：前向执行量化，反向近似恒等梯度。示意实现：

```python
z_quant_st = z_cont + (z_quant - z_cont).detach()
```

这使 PPO 梯度可以穿过量化更新编码器。FSQ 本身不等于拥有大量独立可训练权重的码本。SONIC 共享接口为 64 维 Token；它编码一个运动窗口，而非一个当前时刻的 29 维关节角度，因此不能用 64 大于 29 否定它的压缩作用。

## 6.3 Control Decoder 与 Motion Decoder

$$
a_t=D_c(z_t,s_t^{p}),\qquad \hat g_r=D_r(z_t).
$$

Control Decoder：输入运动意图和真实本体状态，输出身体关节控制目标。Motion Decoder：从 Token 重建 G1 参考运动，为潜空间保留运动学信息提供监督。重建轨迹不是实际执行的控制量。

# 7. SONIC 的 Observation、Action 与 Reward

## 7.1 未来参考运动 vs 历史状态

原论文的代表配置（参见附录超参数表）如下：

| 输入类型 | 参考帧数 | 帧间隔 | 含义 |
|---|---:|---:|---|
| Robot Motion | 10 | 100 ms | 机器人参考运动窗口 |
| Human Motion | 10 | 20 ms | 人体运动窗口 |
| Hybrid Motion | 10 | 100 ms | 下身参考窗口，上身关键点为当前帧 |
| Proprioception | 10 | 20 ms（50 Hz） | 当前及过去的真实本体状态和历史 Action |

若以当前帧为第 1 帧，10 帧间隔 100 ms 的首末时间差为 0.9 秒；按 10 个采样周期计窗口约 1 秒。具体未来帧起始偏移以配置为准。不同版本不统一：默认公开部署的某些模式采用 10 帧、20 ms；low_latency 版本的 SMPL 输入为 4 帧、20 ms（官方称约 80 ms reference lookahead）；v1.1 使用 10 帧 SMPL/wrist horizon，不是 low_latency 版本。这不是总端到端延迟。

本体观测包括关节位置 $q$、关节速度 $\dot q$、根角速度 $\omega$、本体坐标系下的重力向量、历史动作。论文使用 10 步堆叠：

$$
s_t^p=(q,\dot q,\omega,g,a_{-1})_{t-9:t}.
$$

其中 $a_{-1}$ 表示各时刻的前一动作。MLP 可以直接处理拼接后的历史数据，不一定需要 RNN / Transformer。SONIC 可以提前根据参考运动做重心调整，与 GR00T 默认单帧感知输入是不同层级的时间设计。

## 7.2 Action 与 PD 控制

Actor 输出 29 维身体关节控制量，训练时常用对角高斯探索：

$$
a_t\sim\mathcal N(\mu_\theta(o_t),\operatorname{diag}(\sigma_\theta^2)).
$$

实际关节目标通常按默认姿态和比例转换（具体部署代码可能有差异）：

$$
q_t^{des}=q^{default}+s_a\odot a_t.
$$

PD 控制示意：

$$
\tau_t=K_p(q_t^{des}-q_t)+K_d(\dot q_t^{des}-\dot q_t).
$$

这里的 $\tau$ 才是关节力矩，和 Flow Matching 的生成时间或速度场没有关系。仿真器计算下一状态 $s_{t+1}=f_{physics}(s_t,a_t)$；普通 PPO 不需要通过仿真器求导。

## 7.3 Reward 的意义与配置

$$
r_t=R_{tracking}(s_t,g_t)+P(s_t,a_t).
$$

例如跟踪奖励可用指数形式：

$$
r_p=\exp\left(-\frac{\|p^{robot}-p^{ref}\|^2}{\sigma_p^2}\right).
$$

当 $\sigma_p=0.3\,\mathrm m$ 时，误差 0、0.15、0.3、0.6 m 对应奖励 1、0.779、0.368、0.0183（未加权）。该尺度决定误差敏感性，不是通过测试的阈值。具体 root 项及尺度以论文 Table S3 为准。

论文代表性奖励权重（部分，非完整实现）：

| 奖励项 | 权重 |
|---|---:|
| 根位置、根旋转 | 各 0.5 |
| 身体相对位置、旋转 | 各 1.0 |
| 身体线速度、角速度 | 各 1.0 |
| 头、手腕、脚踝等末端位置 | 2.0 |
| Action Rate | -0.1 |
| 关节越限 | -10.0 |
| 非期望接触 | -0.1 |
| 头部与手腕抖动 | -0.005 |

还有脚部加速度等惩罚项。SONIC 减少的是逐任务 Reward Engineering，并未取消人为设计奖励的需求。

# 8. PPO 完整训练流程与数值例子

> [!abstract] PPO 的核心
> 用当前策略在物理环境中采集一批经验，估计动作相对于预期的好坏（Advantage），再适度提高好动作概率密度、降低坏动作概率密度。通过 Clip 限制过度优化旧数据的激励。

## 8.1 Actor、Critic、Environment

| 模块 | 输入 | 输出 | 部署 |
|---|---|---|---|
| Actor | 参考命令、本体感知 | 动作分布参数/关节动作 | 是 |
| Critic | 训练时可用状态、参考命令 | 未来累计折扣奖励估计 | 否 |
| Environment | 状态、动作 | 新状态、Reward、done | 仿真训练时使用 |

SONIC 使用 Asymmetric Actor-Critic：Critic 可以观察精确基座线速度、身体 Link 位姿等仿真特权信息；Actor 只能依赖真机可用的感知信号。避免训练时 Actor 依赖真机无法获得的输入。

## 8.2 Rollout：先收集经验，不逐步更新网络

假设 Actor 在某一维输出 $\mu=0.5,\sigma=0.2$，从高斯分布采样一个控制动作。$\sigma$ 负责探索，和生成模型用于构建数据分布的噪声不同。

$$
a_t\sim\pi_{\theta_{old}}(\cdot\mid o_t),\quad (o_{t+1},r_t,d_t)=\operatorname{Env.step}(a_t).
$$

每步记录：当前 Actor/Critic Observation、动作、Reward、done/timeout、旧 Value、旧动作 Log Probability，以及辅助损失需要的配对运动数据。Rollout 阶段固定旧策略。SONIC 代表配置每 GPU 4096 环境，每个环境 24 步，共 98,304 条 transition。50 Hz 下每环境收集 0.48 秒，Episode 可以跨多个 Rollout。

## 8.3 Critic 预测的是未来累计奖励

$$
V^\pi(s_t)=\mathbb E_\pi\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k}\mid s_t\right].
$$

Critic 不是预测当前 Reward，也不是直接预测最佳动作。它估计在当前策略下继续执行的累计收益。稳定站立可能有高 Value，即将摔倒的状态可能有低 Value，即使当前 Reward 相近。

## 8.4 Advantage 与 GAE

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

若预期累计收益为 10，某动作实际/估计收益为 12，则优势为 +2；若为 7，则为 -3。PPO 使用估计而非真实的无限期 Q 值。

$$
\delta_t=r_t+\gamma(1-d_t)V_{old}(s_{t+1})-V_{old}(s_t).
$$

$$
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}.
$$

$\gamma$ 是奖励折扣，$\lambda$ 是 GAE 的偏差-方差权衡参数。非终止的 Rollout 末尾应使用下一状态 Value bootstrap；真正终止时未来价值为 0。时间上限截断需按实现正确处理，不一定等同真正终止。

### 完整数值例子（教学示意）

设 $\gamma=0.99,\lambda=0.95$，三步后真正终止：

| Step | Reward | 当前 Value | 下一步 Value | TD Error |
|---:|---:|---:|---:|---:|
| 0 | 0.8 | 1.5 | 1.0 | 0.29 |
| 1 | 0.6 | 1.0 | 0.5 | 0.095 |
| 2 | 0.2 | 0.5 | 0 | -0.3 |

从后往前：

$$
A_2=-0.3,
$$
$$
A_1=0.095+0.9405(-0.3)=-0.18715,
$$
$$
A_0=0.29+0.9405(-0.18715)\approx0.114.
$$

Step 0 的动作比旧 Critic 的预期好，Step 1、2 比预期差。实际 PPO 通常对一批 Advantage 归一化用于 Actor 优化；Critic 的 return target 应使用未归一化的优势估计。

## 8.5 为什么需要新旧策略概率比？

同一个旧状态、同一个旧 Rollout 中实际采样的动作，用新 Actor 重新计算概率密度，不是重新采样一个动作：

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid o_t)}{\pi_{old}(a_t\mid o_t)}=\exp(\log\pi_\theta-\log\pi_{old}).
$$

对于对角高斯，联合 Log Probability 是各动作维 Log Probability 的和（不是简单对各维 Ratio 求平均）。若旧密度 0.2、新密度 0.28，Ratio 为 1.4。连续动作使用概率密度而非某个精确点的概率。

## 8.6 PPO Clip

$$
J^{CLIP}=\mathbb E_t\left[\min\left(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t\right)\right].
$$

Actor 最大化此目标；代码最小化其负值。若 $\epsilon=0.2$，裁剪区间为 [0.8,1.2]。

| Advantage | Ratio | 未裁剪目标 | Clip 后的 min 目标 | 含义 |
|---:|---:|---:|---:|---|
| +2 | 1.4 | 2.8 | 2.4 | 好动作的概率提高过多，不再额外激励 |
| +2 | 0.5 | 1.0 | 1.0 | 好动作被压低，仍需纠正 |
| -2 | 0.5 | -1.0 | -1.6 | 坏动作已明显降权，不再额外激励 |
| -2 | 1.4 | -2.8 | -2.8 | 坏动作被提高，仍有惩罚 |

Clip 不意味着每个动作概率或网络参数都被硬限制在 ±20%；共享参数的其他样本梯度仍可能使 Ratio 超出范围，实践中也可监控 KL。

## 8.7 Critic Loss、Entropy 与总 Loss

GAE 构造固定的监督目标：

$$
V_t^{target}=V_t^{old}+\hat A_t.
$$

例：旧 Value=1.5，未归一化 Advantage=0.114，则 target=1.614。Critic 损失可使用 MSE（有些实现额外使用 clipped value loss）：

$$
L_V=\mathbb E[(V_\phi(s_t)-V_t^{target})^2].
$$

$$
L_{PPO}=-J^{CLIP}+c_vL_V-c_e\mathcal H(\pi_\theta).
$$

Entropy Bonus 防止动作分布过早收缩而失去探索能力。

## 8.8 一轮 PPO 训练到底更新几次？

论文/代表训练配置（具体以 YAML 为准）：

| 参数 | 数值 |
|---|---:|
| 并行环境 / GPU | 4096 |
| Rollout steps | 24 |
| Learning epochs | 5 |
| Mini-batches / epoch | 4 |
| Actor learning rate | 2e-5 |
| Critic learning rate | 1e-3 |
| Gamma | 0.99 |
| GAE lambda | 0.95 |
| PPO clip | 0.2 |
| Entropy coefficient | 0.013 |

每 GPU 98,304 条样本，若均匀分成 4 个 mini-batch，则每个 24,576 条。每轮使用同一批数据重复 5 个 epochs，共 20 次 mini-batch 优化过程。若 Actor/Critic 用独立 optimizer，则每次过程可能含多个 optimizer step，不能笼统等同于只有 20 次参数写入。分布式训练同步梯度。旧 Log Probability、旧 Value 与计算出的 Advantage 在该轮固定。

```mermaid
flowchart TD
    A[固定旧 Actor/Critic] --> B[并行仿真 Rollout]
    B --> C[存入 Buffer]
    C --> D[Bootstrap / GAE / Return]
    D --> E[固定旧策略概率与训练目标]
    E --> F[5 epochs × 4 mini-batches]
    F --> G[重新计算新策略 logprob 与 value]
    G --> H[PPO + SONIC 辅助 Loss]
    H --> I[反向传播更新网络]
    I --> J[下一轮采集]
    J --> A
```

# 9. SONIC 的联合损失和 Dropout

## 9.1 SONIC 的四项联合损失（论文 3.2 节）

$$
\boxed{L=L_{PPO}+L_{recon}+L_{token}+L_{cycle}}
$$

**Reconstruction：** 三种 Token 都要能重建 G1 参考运动。

$$
L_{recon}=\|D_r(z_r)-g_r\|^2+\|D_r(z_h)-g_r\|^2+\|D_r(z_m)-g_r\|^2.
$$

**Token Alignment：** 同一个源动作的不同命令形式在共享潜空间内对齐。

$$
L_{token}=\|z_r-z_h\|^2+\|z_r-z_m\|^2+\|z_m-z_h\|^2.
$$

**Cycle Consistency：** 从人体 Token 重建 G1 运动，再编码回 Robot Token，强化表征一致性。

$$
L_{cycle}=\|E_r(D_r(z_h))-z_r\|^2.
$$

具体实现中重编码及量化位置以代码为准。这四项在同一训练循环中联合优化，而不是先训练完 PPO 再独立训练 Token Encoder。

| Loss | Encoder（含量化梯度路径） | Control Decoder | Motion Decoder | Critic |
|---|---|---|---|---|
| PPO Actor / entropy | 是 | 是 | 否 | 否 |
| PPO Critic | 否（独立 Critic 时） | 否 | 否 | 是 |
| Reconstruction | 是 | 否 | 是 | 否 |
| Token Alignment | 是 | 否 | 否 | 否 |
| Cycle | 是 | 否 | 是 | 否 |

PPO 让 Encoder 表征受到实际控制奖励约束。辅助损失让表征保留运动结构、对齐不同动作输入。FSQ 的 STE 负责反向梯度近似传递。

## 9.2 普通 Dropout、State Dropout 与 Encoder Sampling

| 机制 | 含义 | 部署时 |
|---|---|---|
| 普通 Dropout | 随机丢弃网络激活或 Attention 相关元素，作为正则化 | eval 模式关闭 |
| State Dropout | 按样本随机遮蔽整个 State 编码特征 | 正常推理关闭训练随机丢弃 |
| Encoder Sampling | 为环境/episode 选择一个运动输入 Encoder | 根据外部命令选定接口 |
| Domain Randomization | 改变仿真物理属性、施加扰动、传感器噪声 | 不主动随机训练物理参数 |

GR00T N1.7 源码讨论中的代表配置包含 attention/dropout 0.2、final_dropout=True；曾看到模型配置 state_dropout_prob=0.8，而 Fine-tuning CLI 默认 0.2。这些是不同配置层的值，不应当作所有 checkpoint 的实际训练概率，需读取有效参数确认。State Dropout 可减少对本体状态的过度依赖，但过高概率也可能损害强状态依赖任务。

SONIC 通过 `encoder_sample_probs` 一类配置进行 Encoder 选择，使共享 Decoder 能在不同命令来源下学习控制。PPO 前向控制可以选择其中一条路径，而辅助损失可使用同步配对的数据。它并不是普通神经元 Dropout。SONIC 特定发布模型的 MLP 内部是否启用普通 Dropout、实际概率，本文未独立核实，不作为其核心创新。

## 9.3 其他训练技巧

- Domain Randomization：随机地面摩擦、质心等参数，施加基座速度扰动、参考命令噪声，提升 sim-to-real 鲁棒性。
- Adaptive Motion Sampling：将参考数据分段，结合失败率增采难跟踪片段，同时保持整体覆盖，避免只练简单动作。
- 多 GPU 并行 Rollout 和分布式优化：提升数据吞吐与大批量优化稳定性。

# 10. GR00T 如何学习 SONIC Motion Token

## 10.1 标签从哪里来？

先训练 SONIC，然后固定它，通过 VR 等方式遥操作 G1 完成任务。每一时刻记录已经用于控制的 Token 和手部动作、图像、语言、本体状态。通常记录成功示范并进行质量检查。

```mermaid
flowchart TD
    T[人类示范/VR 输入] --> E[SONIC Encoder]
    E --> Z[示范 Token z*]
    Z --> D[固定 SONIC Decoder]
    S[实际机器人状态] --> D
    D --> G[G1 执行任务]
    G --> S
    Z --> DS[同步示范数据集]
    S --> DS
    C[相机 / 语言 / 手部指令] --> DS
    DS --> F[GR00T Flow Matching Fine-tuning]
```

一帧有效动作：

$$
a_t^*=[z_t^*,h_t^{left},h_t^{right}]\in\mathbb R^{78},\qquad 78=64+7+7.
$$

这里的双手动作是每手 7 维手指关节目标，和 SONIC 的身体 29 维输出是不同控制路径。配置取未来 40 帧形成 $A^*\in\mathbb R^{40\times78}$。

## 10.2 官方 Loss 到底是什么？

标准 N1.7 + SONIC Fine-tuning 是离线生成式模仿学习：根据带噪动作和条件预测 Flow Velocity，使用 masked MSE。不是单独回归最终 Token MSE，也不在每个训练 batch 运行 SONIC 或物理仿真计算跟踪误差。

$$
X_\tau=(1-\tau)\epsilon+\tau A^*,\qquad v^*=A^*-\epsilon.
$$

$$
L_{FM}=\mathbb E\big[\|v_\theta(X_\tau,\tau,I,S,L)-v^*\|^2\big].
$$

因此用户提出的“应该把生成 Token 送入 SONIC，再根据执行情况更新 GR00T”是额外可研究的动力学感知后训练，不是该标准工作流的训练步骤。已采集的 Token 在示范时确实驱动过 SONIC，但这不等于微调期间反向传播经过 SONIC。

# 11. GR00T 是否应该利用 SONIC 执行结果训练

## 11.1 为什么 Token 误差不一定等于控制误差？

假设三个候选 Token 的误差与真实执行效果如下（纯教学示例）：

| 候选 | Token MSE | 实际根跟踪误差 |
|---|---:|---:|
| A | 0.01 | 80 mm |
| B | 0.03 | 10 mm |
| C | 0.05 | 30 mm |

按 Token MSE，A 最好；按实际执行代价，B 最好。Decoder 对不同潜空间方向的敏感度不一样。固定机器人状态 $s$，对 $D(z,s)$ 一阶展开：

$$
D(z+\Delta z,s)-D(z,s)\approx J_z\Delta z,\qquad J_z=\frac{\partial D}{\partial z}.
$$

$$
\|\Delta a\|^2\approx\Delta z^\top J_z^\top J_z\Delta z.
$$

普通 Token MSE 对应单位矩阵度量；控制输出一致性对应局部 $J^\top J$ 度量，与高斯–牛顿近似有联系。若 $D$ 输出 29 维而 $z$ 为 64 维，则单步 $J_z^\top J_z$ 的秩不超过 29，部分 Token 方向可能对当前动作不敏感，却对未来动作有影响。所以单步 Decoder 度量不等于完整动力学轨迹代价。

## 11.2 为什么官方工作流采用离线模仿学习？

离线数据可以高效 batch 训练，不需每次模型更新都执行仿真或真机任务；常规物理仿真器的 step 接口不提供跨整个轨迹的可微计算图；而运动跟踪准确也不等于任务完成（机器人原地站立可以极稳，但没有拿起杯子）。这都是解释该设计取舍的合理因素，不代表论文证明其他方案一定更差。

## 11.3 方案 A：Decoder-aware Loss（可微控制一致性）

对干净预测 Token $\hat z$ 与示范 Token $z^*$，固定同一状态：

$$
L_{decoder}=\|D(\hat z,s)-D(z^*,s)\|^2,
\qquad L=L_{FM}+\lambda L_{decoder}.
$$

Flow Matching 预测的是速度，不可直接把速度作为 Token 输入。在本文时间约定下，一步干净动作估计可写为：

$$
\hat A=X_\tau+(1-\tau)\hat v.
$$

这由直线插值代数关系得到；使用真实模型预测时只是近似，也可通过可微积分生成最终动作。使用前应反归一化，并确保 Token 表示及 Decoder 输入格式一致。若使用硬量化，梯度需额外处理。

```python
sonic.eval()
for p in sonic.parameters():
    p.requires_grad_(False)

# pred_token 由 GR00T 的可微计算图生成
pred_action = sonic(pred_token, robot_state)
with torch.no_grad():
    target_action = sonic(target_token, robot_state)
loss = torch.nn.functional.mse_loss(pred_action, target_action)
loss.backward()
```

**冻结参数并不阻止梯度对网络输入传播。** 不要把预测分支也包进 `torch.no_grad()`，否则 GR00T 得不到该 Loss 的梯度。这种方法不需要执行仿真，但只约束固定状态下的控制输出，不保证未来真实跟踪误差更小。

## 11.4 方案 B：冻结 SONIC，RL Post-training GR00T

```mermaid
flowchart TD
    V[GR00T 生成候选动作块] --> Z[Motion Token]
    Z --> D[冻结的 SONIC Decoder]
    S[本体状态] --> D
    D --> E[物理环境执行]
    E --> S
    E --> R[任务 Reward / 稳定性 / 跟踪代价]
    R -. RL 参数更新 .-> V
```

上层策略输出运动 Token，下层策略固定执行。可把 SONIC 和物理环境一起视为上层 RL 的执行系统。优化目标可包含任务奖励、姿态稳定、能耗和外部给定的跟踪质量，但不能只奖励易跟踪的动作，否则可能出现原地不动等退化解。

$$
R=R_{task}+\lambda_1R_{track}+\lambda_2R_{stable}-\lambda_3C_{energy}.
$$

类似 [[DiPLO]] 的冻结 Tracker 后训练思想。注意 Flow Matching 通过噪声采样和 ODE 生成动作；给定初始噪声的确定性积分没有直接可用的标准高斯 Actor Log Probability。若采用 PPO，需要定义可求策略概率的随机生成路径、流模型对应的概率估计或其他合适 RL 方法，不能机械套用普通 PPO。梯度不需要穿过物理仿真器。

## 11.5 方案 C：学习执行 Cost Model

通过冻结 Tracker 采集执行标签，训练低成本预测器：

$$
\hat C_\phi(z,s)=f_\phi(h),\qquad h=D_{hidden}(z,s).
$$

上层可生成多个候选 Token，根据预测代价进行排序，也可在生成过程中加入可微代价引导。Cost Model 是昂贵真实 rollout 的近似，不是完美动力学模型；还需处理分布外误差、不确定性、模型被优化器利用的风险。本文第 16 节进一步讨论实验设计。

# 12. SONIC 和 GR00T 的真实部署

## 12.1 SONIC 单独部署

| 模块 | 训练 | 部署 |
|---|---|---|
| Robot / Human / Hybrid Encoder + FSQ | 联合训练 | 选择对应接口；直接 Token 模式可跳过 |
| Control Decoder | 需要 | 必须 |
| Motion Decoder | 辅助重建 | 不必 |
| Critic / Reward / PPO Optimizer | 需要 | 不必 |

训练完成后保存 PyTorch checkpoint（例如 `.pt`），导出 Encoder / Decoder 的 ONNX，配套 `observation_config.yaml`。官方部署支持 TensorRT 加速、C++ 实时控制和 Unitree SDK/DDS。部署时不继续 PPO，只进行前向推理。

```text
PyTorch checkpoint
    -> model_encoder.onnx / model_decoder.onnx
    -> observation_config.yaml（观测组织、历史与参考窗口）
    -> ONNX / TensorRT 推理
    -> gear_sonic_deploy C++ 控制循环
    -> Unitree SDK / DDS
    -> 电机控制
```

只部署 SONIC 可以播放参考舞蹈、进行全身动捕遥操作、结合运动学 Planner 实现速度/方向控制。Kinematic Planner 是独立的学习型运动生成模块，负责构造参考轨迹，不等同于 GR00T 或 SONIC Decoder，也不是传统 MPC。

## 12.2 原论文控制频率与计算平台

| 层级 | 代表频率/耗时 |
|---|---|
| Kinematic Planner | 10 Hz，每 100 ms 更新参考规划 |
| SONIC Actor | 50 Hz，每 20 ms 推理 |
| 机器人指令发送线程 | 500 Hz，每 2 ms 发布 |
| Jetson Orin + TensorRT Policy 前向 | 约 1–2 ms（论文报告的部署配置） |

这些数值针对论文的代表实现，不能将指令线程 500 Hz 等同于电机内部 PD 闭环频率。推理耗时也不等于端到端延迟，后者包含相机、网络、动捕处理、缓冲和控制等。

## 12.3 N1.7 + SONIC 联合部署的默认参数

来源：[VLA Inference 官方指南](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_inference.html)。

| 参数 | 默认值 |
|---|---:|
| VLA 推理请求频率 | 2.5 Hz |
| Action horizon | 40 |
| Action 发布 | 50 Hz |
| SONIC 控制 | 50 Hz |
| 有效动作维数 | 78 |

40 帧以 50 Hz 执行覆盖 0.8 秒；每 0.4 秒重新请求生成动作。在理想时序中，相邻窗口重叠 0.4 秒，即大约 20 帧。实际需要考虑推理延迟、缓冲策略、切换方式、丢帧和通信；不保证严格执行前 20 帧后替换。这个过程具有滚动时域执行思想，但不意味着 VLA 内部使用传统 MPC 优化器。

```text
时间 (s)     0.0       0.4       0.8       1.2       1.6
Chunk 0      [执行部分 | 预测余量]
Chunk 1                [执行部分 | 预测余量]
Chunk 2                          [执行部分 | 预测余量]
SONIC        | | | | | | | | | | | | | | | | | | ... 50 Hz
```

## 12.4 工程软件链路

```mermaid
flowchart TD
    CS[机器人 Camera Server] -->|ZMQ TCP| CL[VLA Inference Client]
    CL -->|REQ/REP| PS[GPU 上的 GR00T PolicyServer]
    PS -->|Action Chunk| CL
    CL -->|ZMQ PUB 动作| CPP[gear_sonic_deploy]
    CPP -->|ZMQ SUB 状态| CL
    CPP --> SDK[Unitree SDK / DDS]
    SDK --> G1[G1 本体]
    G1 --> SDK
    SDK --> CPP
```

PolicyServer 可在 GPU 工作站，Inference Client 可在同一机器或另一设备，SONIC 实时控制程序在机器人侧。将高层推理与低层控制解耦可避免直接将高层推理延迟传递到所有电机控制步骤。

参考启动方式（用于查阅，不是完整可直接运行的安装脚本）：

```bash
# GPU 机器 / Isaac-GR00T 仓库，路径替换为自己的微调模型
uv run python gr00t/eval/run_gr00t_server.py \
  --model-path /path/to/finetuned_model \
  --embodiment-tag UNITREE_G1_SONIC \
  --device cuda:0 --port 5550

# WholeBodyControl 仓库中先使用仿真测试
python gear_sonic/scripts/launch_inference.py --sim \
  --prompt "pick up the apple"
```

安装环境、相机服务、机器人通信、checkpoint、手部硬件及初始姿态需要按对应官方文档配置。真机应先进行仿真验证、限制动作范围、设置急停和超时保护，并确保控制接口匹配硬件。不应认为固定 SONIC 可在 Token 长时间中断时自动保证安全。

# 13. SONIC 相对传统 G1 RL 的价值与实验

## 13.1 必须分清比较对象

| 对比 | 传统专用 RL | 普通 Motion Tracker | SONIC |
|---|---|---|---|
| 任务 | 速度跟踪、专门技能等 | 给定参考运动执行 | 大规模多样运动跟踪 |
| RL 算法 | 常用 PPO | 常用 PPO | PPO |
| Reward | 常按任务设计 | 统一运动跟踪 | 统一运动跟踪 + 正则惩罚 |
| 泛化 | 依赖训练范围 | 可泛化 | 以规模扩展验证泛化 |
| 潜空间接口 | 不一定有 | 不一定有 | 多模态对齐的 64 维 Token |
| 下游应用 | 需适配/重训 | 可作为控制模块 | 动捕、VR、Planner、VLA 共享 |

DeepMimic、PHC、GMT、BeyondMimic、Any2Track 等已有运动模仿和通用 Tracker 研究。SONIC 没有首次发明 PPO、MLP、Actor-Critic、运动跟踪或 Domain Randomization。不能把所有传统策略描述为一动作一模型，也不能将 SONIC 优势完全归于架构。

## 13.2 规模扩展（Scaling）是重要贡献

SONIC v4 Figure 2 分别研究三种尺度（Isaac Lab，训练 50k iterations）：

| Scaling 变量 | 实验规模 |
|---|---|
| 数据 | 4M、10M、22M、100M 帧 |
| 参数 | 1.2M、16M、42M |
| 计算 | 16、32、128 GPUs；约 2k、9k、21k GPU-hours |

旧版本摘要曾报告 9k GPU-hours，v4 最大规模报告约 21k，应明确版本。最大规模约 128 GPUs × 7 天（数量级与 21k GPU-hours 一致）。实验范围内增大数据、模型和计算量能够改善控制表现，不意味着已证明无限外推的 Scaling Law。

| 模型（SONIC size ablation） | Test-content Success | MPJPE-L |
|---|---:|---:|
| 1.2M | 98.0% | 27.7 mm |
| 42M | 99.6% | 23.8 mm |

参数约增加 35 倍，成功率增加 1.6 个百分点，失败率从 2% 降至 0.4%（相对下降 80%），局部跟踪误差降低约 14.1%。对长期运行来说尾部失败率重要，但收益不与参数量成正比。

## 13.3 与其他 Tracker 的对比

论文使用三种测试集：

| 测试集 | 描述 |
|---|---|
| Test-content | 7016 段、182 个训练未见子类别 |
| Test-repetition | 9395 段，已知类别的新演绎 |
| PHUMA | 68326 段，来自不同重定向流程的外部运动数据 |

此前讨论引用的 Figure 2 MuJoCo 成功率如下（与上面 Isaac Lab 模型尺度实验不是同一组）：

| 测试集 | SONIC | BeyondMimic | Any2Track |
|---|---:|---:|---:|
| Test-content | 98.5% | 82.0% | 61.6% |
| Test-repetition | 99.2% | 85.4% | 69.4% |
| PHUMA | 97.2% | 73.8% | 78.5% |

此前讨论中还引用局部误差 23.7 mm vs BeyondMimic 40.9 mm（约下降 42%）。这些图中读取的数值应以原论文 Figure 2 为准；局部误差通常统计成功跟踪的片段，不是所有失败样本也计入。基线使用不同训练数据、训练规模及实现（BeyondMimic 等从单动作方法改训多动作），所以结论是 SONIC 整体系统在该实验设置下更强，而不是已经隔离验证了其架构必然更强。

## 13.4 通用控制器与专用控制器

论文在速度指令测试中，SONIC + Planner 存活 197/200（98.5%），OpenHomie 存活 86/200（43%）。这说明通用跟踪策略结合规划器在特定速度测试中可以超过专用控制器，但不代表所有地形、速度范围、精度、能耗或扰动场景都占优。

## 13.5 Motion Token 的真实下游价值

| 上层输出 | 下层执行 |
|---|---|
| 直接关节控制目标 | PD，VLA 需要承担更多闭环稳定性学习 |
| 显式参考运动 | 预训练 Tracker，已实现部分动力学解耦 |
| SONIC Token | 共享 Control Decoder，提供学习型动作接口 |

SONIC 并不是通过 64 维小于 29 维来提升性能（64 实际更大）。其潜空间表示参考运动窗口，经过多模态对齐与 PPO 联合训练，可能更适合 VLA 学习。

论文 Table 1(B) 的真机对比使用 GR00T N1.5（不要误记为 N1.7）：

| 任务 | SONIC FSQ Token | 显式 SMPL 姿态 |
|---|---:|---:|
| 抓胡萝卜 | 75% | 60% |
| 用脚踩开垃圾桶 | 70% | 20% |
| 把可乐罐放入垃圾桶 | 60% | 0% |
| 平均（论文取整） | 68% | 27% |

每任务约 10–20 次试验。这个消融说明潜空间具有实际下游价值，但并没有证明 Token 一定优于所有显式 G1 参考轨迹，更不证明它拥有最优动力学度量。

## 13.6 真机与局限

论文 124 段真机测试：仿真 124/124、真机 123/124 成功。此前讨论中引用的局部误差对比为整体 22.3/25.7 mm、上身 21.8/22.2 mm、脚部 29.0/53.7 mm（仿真/真机，见 Figure 2 K–L）。这些是特定测试动作与硬件条件的结果，脚部接触仍存在 sim-to-real 误差。

SONIC 不保证任意运动都可执行；复杂地形、外物接触、极端低姿态、多点接触、物体操作与安全保证仍有局限。需要全局轨迹时还应评估 root drift，而非只使用 root-relative 指标。换机器人本体也未必能直接复用同一 Decoder。

# 14. 为什么小模型也有很高的未见运动成功率

## 14.1 98% 的小模型本身也是 SONIC

1.2M 并非专用走路模型，而是 SONIC 模型规模消融的缩小版本。小参数量不等于小数据量；它仍享有该框架、训练分布及运动跟踪任务设置。因此不能把 98% 当成普通 G1 RL 的普遍表现。

## 14.2 未见运动不等于未见动力学

训练动作可以包括走路、挥手、单脚站立、转身；未见的组合动作“一边走一边挥手转身”涉及许多已经学习过的局部控制规律。G1 不会因为舞蹈名称不同而改变自身动力学方程：

$$
M(q)\ddot q+C(q,\dot q)\dot q+G(q)=S^\top\tau+J_c^\top f_c.
$$

$M$ 为惯性矩阵，$C\dot q$ 为科里奥利/离心项，$G$ 为重力，$S$ 为执行器选择矩阵，$\tau$ 为关节力矩，$J_c^\top f_c$ 为接触广义力。不同动作共享物理规律，但接触模式、外力及状态分布可能变化；因此泛化并非必然，尤其跨越训练分布时。

## 14.3 Tracker 已经知道未来参考运动

GR00T 要理解环境与任务、决定未来做什么；Tracker 不用创造舞蹈，而是每个控制步跟踪已知参考窗口。它不必把整个舞蹈记忆在权重里，只需根据当前状态求合适的反馈动作。丰富数据、参考前瞻、密集 Reward、历史感知与固定本体动力学共同使得小网络也可以表现很强。

## 14.4 成功率阈值与精度要分开

SONIC v4 的跟踪失败定义：根高度或末端执行器高度偏离参考超过 0.25 m。主要衡量严重偏差/摔倒类失败，不能解释为所有身体点都精确跟踪，更不能解释为全局根节点位置误差小于 0.25 m。

MPJPE-L 是 root-relative 身体位置误差，论文使用 14 个身体 Link。应区分：

| 指标 | 意义 |
|---|---|
| Success / failure | 严重跟踪失败比例 |
| MPJPE-L | 根相对身体姿态位置误差 |
| Root Position Error | 全局轨迹跟踪误差 |
| Velocity / Acceleration Error | 动态跟踪质量 |
| Contact Accuracy | 接触位置、时刻及力等 |
| Disturbance Recovery | 受扰动恢复能力 |
| Energy / Torque | 控制代价与硬件负担 |

> [!important] 不摔 ≠ 跟得准
> 小模型的 98% 反映特定分布与阈值下成功跟踪的比例，不等于 98% 完美复现参考轨迹。测试集中的未见运动不意味着未知地形、任意物理条件或不可执行的动作。数据重定向与过滤也会影响难度。

# 15. G1 动力学知识究竟在哪里

## 15.1 先纠正术语

Motion Tracker 通常是整个运动跟踪策略；SONIC 中的 Motion Encoder 只是 Tracker 的一个模块。应比较的是 Motion Encoder、Motion Token 与 Control Decoder，而不是将整个 Tracker 和其中一个 Decoder 当作独立系统。

$$
z=E(g),\qquad h=D_{hidden}(z,s),\qquad a=D_{out}(h).
$$

## 15.2 从输入、输出和训练约束判断

| 模块 | 输入 | 更可能包含什么 |
|---|---|---|
| Motion Encoder | 参考运动窗口 | 运动学结构、运动节奏、控制相关先验 |
| Motion Token | 编码后的运动意图 | 动作类型、速度、支撑切换等潜在特征 |
| Control Decoder 权重 | 训练所得参数 | 由 PPO 学习的状态相关反馈控制规律 |
| Control Decoder 隐藏层 | Token + 真实状态/历史 | 目标与本体状态之间的控制相关表征 |
| Critic | 含特权信息的训练观测 | 当前策略下未来累计奖励相关信息 |

对于完全相同的 Token（例如快速抬左腿），机器人当前状态可以是稳定、向前倾斜或向后倾斜。Encoder 不直接观察真实本体状态（坐标变换或命令生成预处理可能依赖当前朝向等，应以实现为准），所以固定 Encoder 输入时 Token 相同。Control Decoder 同时观察状态，可以输出不同控制补偿。

$$
D(z,s_1)\neq D(z,s_2)\quad\text{即使 } z \text{ 相同}.
$$

## 15.3 Motion Token 也可能包含动力学先验

因为 PPO 梯度通过 Control Decoder、FSQ 的 STE 传给 Encoder，Encoder 不仅在做几何重建，也受到控制执行目标的约束。快速抬腿和缓慢抬腿终点相同，但动态负担不同，网络可能保留对执行有帮助的时间信息。

这不意味着 Token 知道当前机器人是否被推了一把、真实摩擦或质量变化。固定输入时确定性 Token 不会因为隐藏的实际状态不同而自动变化。

## 15.4 Control Decoder 不是完整动力学模型

| 概念 | 数学形式 | 能做什么 |
|---|---|---|
| Forward Dynamics | $s_{t+1}=f(s_t,a_t)$ | 给任意动作预测状态转移 |
| 逆动力学 | $\tau=f^{-1}(q,\dot q,\ddot q,\ldots)$ | 根据期望运动求所需力矩（有适用条件） |
| SONIC Feedback Policy | $a=D(z,s)$ | 给定目标与状态输出控制目标 |
| World Model | 预测/建模未来世界状态 | 想象或预测环境变化 |
| Cost Model | $\hat C=f(s,g,\ldots)$ | 估计未来执行代价 |

SONIC 的策略更像学习型反馈控制器，利用了动力学规律，但不一定显式保存完整惯性矩阵、摩擦参数或可用于任意反事实动作的状态转移函数。熟练骑车的人会调节平衡，却不一定能预测任意转把动作后的精确物理状态。

因此，“真正的 G1 动力学模型信息主要在 Decoder”应理解为有待检验的表征假设，而不是已经证实的网络内部物理参数定位。G1 显式动力学仍存在于机器人模型、物理仿真器及控制系统中；SONIC 学习的是与其训练目标相关的隐式控制知识。

# 16. 与 Tracker 代价模型研究的结合

## 16.1 研究问题

延续此前的研究主题：**用 Tracker 内部表征降低代价模型的校准成本**。核心假设是：预训练 Tracker 的隐藏层已学习到部分非线性动力学控制关系，因此轻量的下游模型可以用更少标签预测未来跟踪代价。

这不是 SONIC 原论文已验证的结论。SONIC 证明了共享 Token 对 VLA 有下游价值，但没有直接证明 Decoder 表征的 Ridge Regression 样本效率一定更高。

## 16.2 为什么优先研究 Decoder 隐藏层？

```mermaid
flowchart TD
    R[候选参考运动] --> E[冻结 Motion Encoder]
    E --> Z[Token z]
    Z --> D[冻结 Control Decoder]
    S[机器人状态与历史] --> D
    D --> H[某一隐藏层特征 h]
    H --> A[原 Action Head]
    H --> C[新 Cost Head]
    A --> EXEC[机器人执行]
    C --> P[预测未来跟踪代价]
```

同一个快速迈步 Token，在稳定状态下未来误差可能为 10 mm，在严重失衡状态下可能为 100 mm（假设示例）。若 Cost Model 仅输入 Token，无法区分这两种情况。隐藏层 $h=D_{hidden}(z,s)$ 同时融合了目标与当前状态，可能使预测更容易。

注意隐藏层是原始输入的确定性函数，不会凭空增加信息；它可以通过预训练将相关信息变成易于线性读取的表征，也可能丢弃对控制无关但对代价预测重要的信息。因此不能预先断言最后一层最优。

## 16.3 与现有 Ridge 实验连接

此前实验的任务定义：一个 D5 决策起点为一个样本；输入为 C0 决策前 `obs_actor[0]`（160 维）；标签是相对于 C0，C1/C2/C3 在未来 50 步平均根节点误差上的差值（mm）。

定义：

$$
J_i=\frac1H\sum_{k=1}^{H}\|p^{root}_{i,k}-p^{root,ref}_{i,k}\|,\qquad H=50.
$$

$$
y=[J_1-J_0,J_2-J_0,J_3-J_0].
$$

如果预测目标为候选策略相对代价：

$$
\hat y=W h+b.
$$

Ridge Objective：

$$
\min_{W,b}\frac1N\sum_n\|y_n-Wh_n-b\|^2+\lambda\|W\|_F^2.
$$

这里与原实验一致的 C0–C3 含义应以自己项目记录为准，本文不另行假定其具体控制策略。若后续改为候选 Token / 参考轨迹的选择，应确保输入包含各候选之间的差异，不能仅根据同一初始状态就假定可预测任意候选的代价。若候选集合固定，单个状态输出固定候选的多维相对代价则可行。

## 16.4 推荐消融设计

| 组别 | Cost Head 输入 | 验证目的 |
|---|---|---|
| A | 本体观测 s | 状态信息基线 |
| B | Motion Token z | 参考运动自身难度 |
| C | s + z | Decoder 完整输入基线 |
| C2 | s + 原始参考运动 g | 检验 Token 压缩是否损失信息 |
| D | Decoder 第一层激活 | 浅层表征 |
| E | Decoder 中间层激活 | 融合后的控制表征 |
| F | Decoder 最后隐藏层 | 接近 Action 决策的特征 |
| G | Actor Action | 输出本身是否足够 |
| H | Critic 隐藏层或 Value（若可获得） | 未来收益相关特征；注意特权信息 |
| I | 随机初始化 Decoder 隐藏层 | 控制随机非线性映射收益 |
| J | 隐藏层 + 原始观测 | 检查表征的信息互补性 |

最重要的对照：C vs E vs I。若 E 比完整输入与随机网络都好，且在公平条件下稳定成立，才能更有力地支持 RL 预训练表征的价值。另可比较不同 SONIC 规模或普通 Tracker（但不要混淆策略本身的强弱与特征可预测性）。

## 16.5 实验公平性与数据效率

- 固定执行控制器、初始状态、候选方案、真实 rollout 标签及数据划分，只改变特征提取方法。不同 Tracker 的表征可以对同一固定标签任务做 probe；如果同时改变执行策略，需单独报告那是系统级比较。
- 控制输入信息范围。若 Critic 使用仿真特权信息而 Actor 不使用，要分开比较，不能将 privileged feature 的优势当成普通可部署表征的优势。
- 控制维度和容量：标准化在训练 fold 内拟合；可用训练集内 PCA 到相同维度或控制 Ridge 正则，随机网络与预训练网络采用相同维度/架构。不能用全数据拟合 PCA、归一化或调参。
- 按 motion / Episode / 决策起点分组划分，不把相同起点的候选或相邻窗口分到训练和测试两侧。
- 使用既有四折外层测试、内层超参数选择，绘制 10、20、50、100 等训练样本预算下的误差曲线；预算受可用训练池限制。小样本需明确内层验证如何分配，不能使用外层测试调参。
- 固定外层 split；对子样本随机选择用多个 seed，所有方法共享每个 seed 的样本集合。报告均值、离散程度和配对比较，避免把 seed 重复误当独立测试样本。

## 16.6 指标：MSE、MAE、Gain、Regret

$$
\mathrm{MSE}=\frac1{ND}\sum_{n,j}(\hat y_{nj}-y_{nj})^2,\quad
\mathrm{MAE}=\frac1{ND}\sum_{n,j}|\hat y_{nj}-y_{nj}|.
$$

若标签为 mm，MSE 的单位为 mm²，MAE 为 mm。RMSE 为 MSE 的平方根。若选最小预测代价：$\hat i=\arg\min_i\hat J_i$；Oracle 为 $i^*=\arg\min_i J_i$。

以 C0 为基线的一种常见定义：

$$
\mathrm{Gain}=J_0-J_{\hat i},\qquad
\mathrm{Regret}=J_{\hat i}-J_{i^*}.
$$

Gain 越高越好（负值表示比 C0 差）；Regret 越低越好，Oracle Regret 为 0。若项目已使用其他归一化或符号约定，遵循原实验脚本。固定策略 baseline（始终 C0 或仅在训练集确定的最佳固定候选）、随机选择及 Oracle 都值得报告。Oracle 是理论上限，不是可部署方法。

## 16.7 进一步探究哪些信息真的存在于隐藏层

建议从可证伪的 probing 入手：预测下一步状态变化、当前跟踪误差、未来 H 步误差、稳定性指标；比较不同网络层、不同候选扰动及 OOD 条件。若能预测动力学相关量，只能说明表征保留了对这些 probe 有用的信息，不能证明网络形成了完整动力学方程。也可研究 Decoder Jacobian $J_z$、跨层敏感性、控制输入方向与未来代价的关系。

进一步研究问题：随着 Tracker 的预训练数据、计算和容量增大，内部表征的下游线性可读性是否提升？小模型控制能力已经饱和时，表征收益是否继续增长？应该通过样本效率曲线验证，而不是仅比较最终大样本 MSE。

# 17. GR00T 2 与世界动作模型

NVIDIA 在 2026 年 11 月公开 GR00T 2 研究，将联合视频/动作建模作为新一代路线。与 N1.7 的动作生成概念区别可表达为：

$$
\text{VLA: }p(A_{future}\mid I_t,L,S_t),
$$

$$
\text{WAM: }p(V_{future},A_{future}\mid I_t,L,S_t).
$$

这里 $V_{future}$ 表示未来视频或其 latent。该公式用于理解联合生成的思想，不是完整的 GR00T 2 训练目标。它与 [[DiT4DiT]] 的视频动力学与动作联合建模研究方向相近。预测未来视频可以帮助学习动作与世界变化的关联，但不自动保证获得精确可用于任意控制的物理模型。

官方 [GR00T 2 项目主页](https://research.nvidia.com/labs/gear/gr00t-2/) 报告 Turbo 为 2B 级别的联合视频动作模型；G1 机载 Jetson Thor 的优化预测延迟约 124 ms（RTX 5090 约 38 ms）；每次规划约 1.6 s 全身 Token，约每秒重规划，SONIC 以 50 Hz 执行。此处仅记录研究展示，不把 GR00T 2 的运行参数与 N1.7 参考部署参数混用，也不推断 GR00T 2 完整训练代码已经发布。

# 18. 易混概念与复习清单

| 常见问题 | 一句话答案 |
|---|---|
| GR00T 默认看几帧？ | N1.7 G1 SONIC 配置是当前一帧图像和状态、语言；其他本体/版本可不同。 |
| GR00T 预测多少帧？ | 该配置 40 帧，每帧有效 78 维。 |
| SONIC 必须同时给三种动作吗？ | 否，三种 Encoder 为可选接口；直接 Token 可绕过它们，但本体状态始终重要。 |
| SONIC 的时间窗口？ | 历史本体状态 + 未来参考窗口，具体配置因模式和 checkpoint 而异。 |
| Dropout 是什么？ | 普通 Dropout、State Dropout 与 Encoder Sampling 是三种机制。 |
| 加噪每维一样吗？ | 样本通常共享时间/噪声系数，各标量独立采样高斯噪声。 |
| Loss 对每个标量平均吗？ | 标准等权 MSE 是，GR00T 对有效 mask 元素求平均。 |
| Flow Velocity 是机器人速度吗？ | 不是，是生成空间中的插值/概率流速度。 |
| GR00T 直接用 Token MSE 吗？ | 标准训练对 Flow Velocity 做 masked MSE，监督来自示范 Token。 |
| 微调 GR00T 时运行 SONIC 算 Reward 吗？ | 标准离线工作流不需要；可扩展为 Decoder-aware 或 RL 后训练。 |
| 冻结 Decoder 能传梯度吗？ | 能，冻结权重不等于 `no_grad`。 |
| PPO 为什么要 Critic？ | 估计未来累计奖励，为优势估计提供基准。 |
| PPO 为什么要 Ratio / Clip？ | 用旧数据估计新策略变化，抑制过度提高好动作或降低坏动作概率的激励。 |
| PPO 部署时还运行吗？ | 不需要，部署 Actor 前向即可。 |
| SONIC 核心创新是新 RL 吗？ | 不是，是通用跟踪的规模化、潜空间对齐与复用接口。 |
| 小模型 98% 是普通 G1 RL 吗？ | 不是，是 SONIC 1.2M 消融模型。 |
| 跟踪成功率代表精度吗？ | 不代表，需另测 MPJPE-L、全局根误差、接触质量等。 |
| 动力学知识主要在哪里？ | 参考先验可能在 Encoder，状态相关控制知识更可能在 Decoder；需实验验证。 |
| Decoder 是 World Model 吗？ | 不是，控制策略不等于前向状态转移模型。 |
| 为什么提取隐藏层做 Cost Model？ | 可能以少量标签复用已学习的非线性控制特征，但仍需公平消融。 |

# 19. 论文、源码与阅读路线

## 19.1 一手来源

- [SONIC: Supersizing Motion Tracking for Natural Humanoid Whole-Body Control，arXiv v4 全文](https://arxiv.org/html/2511.07820v4)：重点阅读 §2.1、Figure 2、§2.5 Table 1、§2.6、§3.1、§3.2 和 Appendix Table S2/S3/S4。规模和失败定义以此版本为准。
- [SONIC 项目主页](https://nvlabs.github.io/GEAR-SONIC/)
- [GR00T-WholeBodyControl 官方仓库](https://github.com/NVlabs/GR00T-WholeBodyControl)
- [WholeBodyControl 官方文档](https://nvlabs.github.io/GR00T-WholeBodyControl/)
- [SONIC 模型权重](https://huggingface.co/nvidia/GEAR-SONIC)
- [SONIC 数据采集文档](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/data_collection.html)
- [VLA Workflow：采集、微调与部署](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_workflow.html)
- [VLA Inference：联合推理参数](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vla_inference.html)
- [GR00T N1 论文](https://arxiv.org/abs/2503.14734)
- [Isaac-GR00T 官方仓库](https://github.com/NVIDIA/Isaac-GR00T)
- [GR00T N1.7-3B 权重](https://huggingface.co/nvidia/GR00T-N1.7-3B)
- [N1.7 embodiment 配置源码](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/configs/data/embodiment_configs.py)
- [N1.7 data config 文档](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_config.md)
- [GR00T 2 官方研究页](https://research.nvidia.com/labs/gear/gr00t-2/)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505)

## 19.2 建议阅读顺序

先看 SONIC §3.2 的网络和四项 loss → Figure 2 的 scaling 与指标 → Table 1 的动作空间消融 → 官方部署模型与 observation YAML → N1.7 数据配置与 Flow Matching action head → VLA Workflow 录制 Token 和微调 → 最后实现 frozen Decoder hidden feature probing。

源码查找关键词：`unitree_g1_sonic`、`delta_indices`、`action_mask`、`noisy_trajectory`、`state_dropout_prob`、`encoder_sample_probs`、`sonic_release`、`observation_config.yaml`、`gear_sonic_deploy`、`model_encoder.onnx`、`model_decoder.onnx`。

## 19.3 相关 Obsidian 笔记

- [[Diffusion 与 Flow Matching]]
- [[PPO 强化学习]]
- [[DiPLO]]
- [[DiT4DiT]]
- [[UMI-on-Air]]
- [[RLT]]
- [[Tracker 内部表征与代价模型]]
- [[mjlab 实验与 Ridge Regression]]

以上为建议的双链名称，需与你 Vault 中实际文件名对齐。

---

> [!summary] 最终总结
> SONIC 将丰富的参考动作数据转化为密集的 PPO 训练目标，通过共享量化潜空间与多模态对齐，训练出一个通用全身反馈控制器。GR00T 将语言、视觉、本体状态映射到未来 Token 和手部动作，通过离线 Flow Matching 学习示范动作分布。两者结合让任务生成和动力学控制解耦。对于后续研究，更重要的是检验 Control Decoder 的内部表征是否能够以少量标签支持对未来控制代价的预测，而不是直接假设它已经学习出完整的 G1 动力学模型。
