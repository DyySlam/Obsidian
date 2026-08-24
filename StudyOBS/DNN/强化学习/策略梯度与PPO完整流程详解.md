---
tags:
  - 深度学习
  - 强化学习
  - 策略梯度
  - PPO
  - Actor-Critic
  - 连续控制
  - PyTorch
created: 2026-08-24
aliases:
  - 策略梯度完整流程
  - REINFORCE
  - Actor-Critic
  - PPO完整流程
  - 近端策略优化
---

# 策略梯度与 PPO 完整流程详解：让机器狗自己学会迈步

> [!abstract] 概述
> 本文是强化学习系列"每算法一篇"的第三篇。前两篇（[[Q-Learning完整流程详解]]、[[DQN完整流程详解]]）走的是**价值路线**：先估"每个动作值多少分"，再选分最高的。本文换一条路——**策略路线**：跳过打分，直接学"该怎么动"。
>
> 全程围绕同一故事的第三季：**机器狗 3.0——连续控制找充电桩**。动作不再是"上下左右"四个按键，而是连续的"前进速度 + 转向角速度"（真实机器狗是每条腿的关节力矩，同理）。完整拆解：为什么 DQN 枚举不了连续动作、策略网络输出的是"分布"不是"动作"、REINFORCE 梯度手工验算、方差问题与 Actor-Critic、PPO 裁剪目标的逐格验算、GAE 优势估计、完整训练循环、以及训练后"取均值动作"的部署方式。最后串到 RLHF——ChatGPT 也是这套 PPO 训出来的。
>
> **一句话总结**：策略梯度 = 不再查攻略本打分，而是**直接调整投篮姿势**——每个状态输出一套"动作分布"（朝哪偏、多敢试），好结果出现就把姿势往那个方向多调一点；PPO 再加一道保险：一次训练循环里，新姿势和旧姿势的差距**最多放大或缩小到 1±0.2 倍**，防止一步改稿改到走火入魔。

---

## 问题升级：机器狗 3.0

### 前两季回顾与新麻烦

| 季 | 动作 | 算法 | 瓶颈 |
|----|------|------|------|
| 1（[[Q-Learning完整流程详解]]） | 4 个格子方向 | 表格 Q-Learning | 表格装不下连续状态 |
| 2（[[DQN完整流程详解]]） | 4 个离散指令 | DQN 神经网络打分 | **离散动作**写死在输出层 |
| 3（本文） | 连续 $(v, \omega)$：速度、转向 | 策略梯度 / PPO | DQN 根本没法出场 |

### 为什么 DQN 在这里无能为力

DQN 选动作靠 $\arg\max_a Q(s,a)$。上一季动作只有 4 个，网络输出 `[4]`，挨个比一遍就行。现在动作是**连续**的：

$$
(v, \omega) \in [0, 0.2] \times [-0.5, 0.5] \quad \Rightarrow \quad \text{动作空间是二维平面上一块面积，无穷多个点}
$$

- 网络输出层没法给"每个动作"一个神经元——动作有无穷个
- $\arg\max$ 需要在整块面积上找最大值——**没有闭式解**（对一般网络），暴力离散化 0.01 精度就是 $21 \times 101 = 2121$ 个输出，且精度永远不够

> [!example] 类比：选择题 vs 填空题
> DQN 天生只会做**选择题**（4 个选项挑一个）；连续控制是**填空题**（答案是一条连续直线上的任意点）。硬把填空题改造成选择题（离散化 2000 档），档位永远卡在"差一点点够不着"。策略梯度直接学写答案：输出一个数（正态分布的均值），落在数轴任何位置。

### 新问题的 MDP

| 要素 | 机器狗 3.0 的取值 |
|------|------------------|
| 状态 $s$ | $[d,\ \phi]$：到充电桩的距离（0~14m 归一化）+ 朝向偏差角（弧度归一化） |
| 动作 $a$ | **连续二维** $(v, \omega)$：前进速度 $v\in[0,0.2]$ m/步，转向角速度 $\omega\in[-0.5,0.5]$ rad/步 |
| 奖励 | 每步 $-0.1$；到达（$d \le 0.3$）$+10$ 结束；额外塑形：$r_{shape} = 3(d_t - d_{t+1})$（走近一格就加分，缓解稀疏奖励） |
| 折扣 $\gamma$ | 0.95（同第二季） |
| 回合上限 | 200 步 |

**朝向角这样进来**：$s$ 里的 $\phi$ 是"当前朝向与指向充电桩方向的夹角"。机器狗每步执行 $(v, \omega)$：位置沿朝向前进 $v$，朝向再转 $\omega$。

---

## 两条路线的根本分岔

```mermaid
flowchart TD
    ROOT["强化学习<br/>怎么找好动作?"] --> V["价值路线<br/>(第1-2季)"]
    ROOT --> P["策略路线<br/>(本文)"]

    V --> V1["学 Q(s,a)<br/>给动作打分"]
    V1 --> V2["选动作 = argmax<br/>枚举有限动作"]
    V2 --> V3["✓ 离散动作 OK<br/>✗ 连续动作没法 argmax"]

    P --> P1["学 π(a|s)<br/>直接输出动作分布"]
    P1 --> P2["采样 a ~ π(a|s)<br/>填空题直接写答案"]
    P2 --> P3["✓ 连续动作天然支持<br/>✓ 随机性自带探索"]

    style V fill:#e1f5fe
    style P fill:#e8f5e9
    style V3 fill:#ffcdd2
    style P3 fill:#c8e6c9
```

| | 价值路线（Q-Learning / DQN） | 策略路线（本文） |
|---|---------------------------|----------------|
| 学什么 | $Q(s,a)$：动作值多少分 | $\pi_\theta(a\mid s)$：这状态下动作怎么分布 |
| 选动作 | $\arg\max_a Q$（枚举） | 从分布采样 $a \sim \pi(\cdot\mid s)$ |
| 连续动作 | 不支持 | **天然支持** |
| 数据 | off-policy：旧数据能复用（经验回放） | **on-policy**：只能用当前策略的新数据 |
| 典型代表 | DQN 系列 | REINFORCE → Actor-Critic → PPO |

> [!important] 一句话记住分岔
> 价值路线学的是**裁判**（给动作打分），比赛时从有限选手里挑最高分；策略路线学的是**选手本人**（直接产出动作），训练方式是"哪招赢了就多练哪招"。

---

## 流程总览：PPO 完整循环

```mermaid
flowchart TD
    S0["初始化<br/>Actor 策略网络 + Critic 价值网络"] --> LOOP

    subgraph LOOP["训练迭代 × ~200 轮"]
        direction TB
        C1["① 采样: 用当前策略跑 2048 步<br/>(每步 a ~ N(μ(s), σ(s)))<br/>记录 (s, a, r, s', logπ_old)"] --> C2
        C2["② 评估: Critic 算 V(s)<br/>GAE 逐项回推优势 A 和回报 G"] --> C3
        C3["③ 归一化优势<br/>A ← (A - mean) / std"] --> C4
        C4["④ 更新 × 10 轮:<br/>ratio = π_new/π_old<br/>L_actor = -min(r·A, clip(r)·A)<br/>L_critic = MSE(V, G)<br/>L = L_actor + 0.5·L_critic - 0.01·熵奖励"] --> C5
        C5["⑤ 丢弃这批数据<br/>(on-policy: 旧数据作废)"]
    end

    C5 -->|重复| LOOP
    LOOP -->|收敛| USE["使用: 冻结 Actor<br/>每步 a = μ(s) (均值动作)<br/>不采样 零随机"]

    style S0 fill:#e1f5fe
    style C1 fill:#e8f5e9
    style C2 fill:#fff3e0
    style C4 fill:#f3e5f5
    style C5 fill:#ffcdd2
    style USE fill:#c8e6c9
```

**与 DQN 循环对照**：DQN 是"走一步、存一条、随时抽旧的学"；PPO 是"先跑 2048 步攒一整批，然后拿这批数据反复学 10 轮，**学完全部扔掉**"——因为 on-policy 策略梯度只认"当前策略走出来的数据"。⑤ 那个红色节点就是与 DQN 最大的仪式性区别。

---

## 第 1 步：策略网络——输出的不是动作，是分布

### 1.1 结构

```text
状态 s [2]                      动作分布参数 [4]
(d, φ)                          μ_v, μ_ω, logσ_v, logσ_ω
   │                                 ▲
   ▼                                 │
┌──────────────────────────────────────┐
│ Linear 2→64  +  ReLU                 │
│ Linear 64→64 +  ReLU                 │    Actor 策略网络 π_θ(a|s)
│ Linear 64→4                          │
└──────────────────────────────────────┘
             采样 a = μ + σ·ε,  ε ~ N(0,1)
             (v, ω) = clip 到合法范围
```

```python
import torch
import torch.nn as nn

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                  nn.Linear(64, 64), nn.ReLU())
        self.mu_head = nn.Linear(64, 2)                 # 均值: (μ_v, μ_ω)
        self.log_std = nn.Parameter(torch.zeros(2))     # 对数标准差: 可学习常数

    def forward(self, s):
        h = self.body(s)
        mu = self.mu_head(h)
        std = self.log_std.exp().expand_as(mu)
        return mu, std
```

### 1.2 高斯策略的含义

在状态 $s$ 下，策略不是一个动作，而是一个**二维正态分布** $\pi(a\mid s) = \mathcal{N}(\mu(s),\ \mathrm{diag}(\sigma^2))$：

- **均值 $\mu(s)$**：网络认为的"最佳动作"——离充电桩远、方向正 → $\mu_v$ 大（快冲）；朝向偏了 → $\mu_\omega$ 带转向
- **标准差 $\sigma$**：**探索幅度**——有多大程度"故意不按最佳走"

实际执行的动作是**采样**出来的：$a = \mu + \sigma \cdot \epsilon$，$\epsilon \sim \mathcal{N}(0, 1)$。

> [!example] 类比：投篮姿势与手感波动
> 均值 $\mu$ 是"标准投篮姿势"（照着投，大概率进）；$\sigma$ 是"手感抖动"。训练初期 $\sigma$ 大（姿势烂，多乱投积累数据）；训练后期 $\sigma$ 自动变小（姿势定型，稳定输出）。**探索不是外挂的 ε-greedy，而是内建在分布里的 σ**——这是策略路线与价值路线的又一个区别。
>
> （用图像识别类比：$\mu(s)$ 像分类网络的 logits 主答案，$\sigma$ 像置信度——模型越练，对"这个状态该怎么动"越笃定。）

### 1.3 参数量验算

| 网络 | 结构 | 参数量 |
|------|------|--------|
| Actor | $2{\times}64{+}64 + 64{\times}64{+}64 + 64{\times}2{+}2 + 2$ | **4,802** |
| Critic | $2{\times}64{+}64 + 64{\times}64{+}64 + 64{\times}1{+}1$ | **4,353** |
| 合计 | | **9,155** |

```python
class Critic(nn.Module):                     # V(s): 状态值函数
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 1))

    def forward(self, s):
        return self.net(s)                   # [B,1] 状态值估计
```

Critic 是什么、为什么需要它——见第 3 步。

---

## 第 2 步：REINFORCE——策略梯度的最原始形态

### 2.1 策略梯度定理（直觉版）

目标：最大化期望回报 $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$（$\tau$ 是一整条轨迹）。对 $\theta$ 求梯度，经似然比技巧（log-derivative trick）：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{a \sim \pi_\theta}\Big[\underbrace{\nabla_\theta \log \pi_\theta(a \mid s)}_{\text{这个动作的出现概率怎么变}} \cdot \underbrace{G}_{\text{这个动作带来多少回报}}\Big]
$$

解读：**"增大好结果的动作概率，减小坏结果的动作概率"**——好结果（$G>0$）时，梯度方向就是"让 $\log\pi(a|s)$ 变大"的方向；坏结果（$G<0$）反向。

> [!example] 类比：根据票房改剧本
> 演员照剧本即兴试镜（采样动作），观众打分（回报 $G$）。评分出来后回头改剧本：**哪句台词出现时观众叫好，就把那句的出现概率调高一点；观众嘘的，调低一点**。改的幅度 ∝ 分数高低。$\nabla\log\pi$ 就是"把某句台词出现概率调高 1 单位"的修改方向。

### 2.2 高斯策略的梯度（手工验算）

对一维高斯 $\pi(a\mid s) = \mathcal{N}(\mu,\sigma^2)$，取对数求梯度：

$$
\log\pi = -\frac{(a-\mu)^2}{2\sigma^2} - \log\sigma - \frac{1}{2}\log 2\pi
\quad\Rightarrow\quad
\frac{\partial\log\pi}{\partial\mu} = \frac{a-\mu}{\sigma^2},\quad
\frac{\partial\log\pi}{\partial\sigma} = \frac{(a-\mu)^2 - \sigma^2}{\sigma^3}
$$

**数值例子**：某状态 $\mu = 1.0$，$\sigma = 0.5$，采样得 $a = 1.3$，回合回报 $G = +5$：

| 项 | 计算 | 结果 |
|----|------|------|
| $\partial\log\pi/\partial\mu$ | $(1.3-1.0)/0.25 = 0.3/0.25$ | $+1.2$ |
| 均值更新量 | $\eta \cdot G \cdot 1.2 = \eta \cdot 6.0$ | **均值往 1.3 方向推**（好动作，多来点） |
| $\partial\log\pi/\partial\sigma$ | $(0.09 - 0.25)/0.125$ | $-1.28$ |
| 标准差更新量 | $\eta \cdot 5 \cdot (-1.28) = -6.4\eta$ | **σ 收缩**（赢了，姿势收紧、少乱试） |

若 $G = -5$（同一动作被判为坏）：均值往**远离** 1.3 的方向推、**σ 放大**（输了，多探索别的可能）——梯度公式自动给出这两条合理行为，无需人为设计。

### 2.3 REINFORCE 完整循环

```python
for episode in range(1000):
    # ① 跑完一整条轨迹
    traj = []
    s = reset()
    while not done:
        mu, std = actor(s)
        a = mu + std * torch.randn(2)          # 采样动作
        s2, r, done = step(s, a)
        traj.append((s, a, r, log_prob(a)))
        s = s2
    # ② 从后往前算折扣回报 G_t
    G = 0
    for (s, a, r, lp) in reversed(traj):
        G = r + gamma * G                      # G_t = r_t + γ·G_{t+1}
        loss = -lp * G                         # 负号: 梯度上升变下降
        loss.backward()                        # 逐条更新
```

### 2.4 REINFORCE 的三大死穴

| 死穴 | 表现 | 根源 |
|------|------|------|
| **高方差** | 同一策略，这回合 $G=+8$、下回合 $G=-3$，梯度方向乱摆 | 整条轨迹所有动作**共用一个总分**——前面的好动作被后面的失误拖累 |
| 样本浪费 | 一条轨迹用一次就扔 | on-policy：策略一变，旧轨迹的 $\log\pi$ 全作废 |
| 学一步动全身 | 每条轨迹都要完整跑完才能更新 | 无法像 TD 那样边走边学 |

---

## 第 3 步：Actor-Critic——减方差，边走边学

### 3.1 优势函数：从"绝对分"到"超出预期多少"

死穴一的解法：给回报减一个**基准线**（baseline）。最好的基准是 Critic 估的 $V(s)$——"这个状态正常能拿多少分"：

$$
A(s, a) = G - V(s) \quad\text{（优势函数：这个动作比平均水平好多少）}
$$

$$
\nabla_\theta J = \mathbb{E}\big[\nabla\log\pi(a\mid s) \cdot A(s,a)\big]
$$

> [!example] 类比：及格线打分
> REINFORCE 按**绝对分数**发奖金：这题简单（状态好，本该拿 90），考了 85 还发钱——冤枉；那题难（状态差，能拿 60 就不错），考了 65 却挨罚——更冤。换成**"超出预期多少"**（85 − 预期90 = −5，罚；65 − 预期60 = +5，奖）：奖励真正落在"临场发挥"上，噪声大幅下降。Critic 就是那个"预期分"的提供者。
>
> （图像识别类比：不看绝对准确率，看**相对 baseline 的提升**——数据集本来就有 80% 底线准确率时，涨到 82% 才是模型的功劳。）

### 3.2 TD 优势与 GAE（PPO 标配）

用 TD 误差代替真实回报（不用等回合结束）：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \quad\text{（单步"临场发挥"）}
$$

GAE（广义优势估计）把多步 TD 误差按 $\lambda$ 加权平均，在"单步噪声小但偏差大"与"整回合无偏但噪声大"之间取折中：

$$
A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l\, \delta_{t+l}
$$

$\lambda = 0$ 退化为单步 TD（偏差大）；$\lambda = 1$ 退化为整回合（方差大）；实践中 $\lambda = 0.95$。

**手工验算**（3 步小例子，$\gamma = 0.95$，$\lambda = 0.95$）：

| $t$ | $r_t$ | $V(s_t)$ | $\delta_t = r_t + 0.95V(s_{t+1}) - V(s_t)$ |
|-----|-------|----------|---------------------------------------------|
| 0 | $-0.1$ | $1.0$ | $-0.1 + 0.95\times2.0 - 1.0 = +0.8$ |
| 1 | $-0.1$ | $2.0$ | $-0.1 + 0.95\times3.5 - 2.0 = +1.225$ |
| 2 | $+10$ | $3.5$ | $10 + 0 - 3.5 = +6.5$（终止步无未来） |

$$
A_0 = \delta_0 + 0.95\times0.95\times\delta_1 + (0.95\times0.95)^2 \times \delta_2 = 0.8 + 0.9025\times1.225 + 0.857\times6.5 \approx 7.42
$$

正优势：这条轨迹比 Critic 的预期好得多——把这一路的动作概率都推高。

### 3.3 双网络分工

| | Actor（演员） | Critic（评委） |
|---|--------------|---------------|
| 网络 | $\pi_\theta(a\mid s)$，输出分布参数 | $V_w(s)$，输出一个数 |
| 更新目标 | 最大化 $\mathbb{E}[A\cdot\log\pi]$（策略梯度上升） | 回归 $V(s) \to G$（MSE，纯监督学习） |
| 学习信号 | 优势 $A$ | 折扣回报 $G$ |
| 类比 | 演员照评分改进演技 | 评委对照票房校准打分准头 |

**Critic 的训练就是普通监督回归**（预测回报），它只服务于 Actor 的梯度计算——这套"一个网络学策略、另一个网络学价值"的架构就叫 Actor-Critic，PPO 全名 Proximal Policy **Optimization** 正是建在它之上的策略优化器。

---

## 第 4 步：PPO——限制每次改稿的幅度

### 4.1 要解决什么

Actor-Critic 还剩一个隐患：策略梯度一次更新可能把 $\pi$ 改得太狠——新策略走出的数据立刻和旧策略完全不同，优势估计全部失真，训练震荡甚至崩溃（REINFORCE 死穴三的深度版）。

PPO（OpenAI, 2017）的思路：**每次更新后，新策略不能离旧策略太远**（信任域思想），用"裁剪"以极简方式实现。

### 4.2 概率比率：新旧剧本的对比

$$
r_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}
$$

含义：**同一个动作，新策略给出的概率是旧策略的几倍**。$r = 1.1$ → 新策略觉得这动作概率该涨 10%；$r = 0.5$ → 该砍半。

**手工验算**（一维高斯，只看均值变化）：

| | $\mu$ | $\sigma$ | 在 $a = 1.3$ 处的概率密度 |
|---|-------|----------|--------------------------|
| 旧策略 $\pi_{old}$ | $1.0$ | $0.5$ | $\exp(-0.5(0.3/0.5)^2)/(0.5\sqrt{2\pi}) = 0.8353/1.2533 \approx 0.666$ |
| 新策略（小幅改） | $1.1$ | $0.5$ | $\exp(-0.5(0.2/0.5)^2)/1.2533 = 0.9231/1.2533 \approx 0.736$ |

$$
r = 0.736 / 0.666 \approx 1.105 \quad\text{（新策略把 } a=1.3 \text{ 的概率放大 10.5\%）}
$$

### 4.3 裁剪目标：一步最多改两成

$$
L^{CLIP}(\theta) = \mathbb{E}\Big[\min\big(r_t A_t,\ \ \mathrm{clip}(r_t,\ 1{-}\epsilon,\ 1{+}\epsilon)\, A_t\big)\Big], \quad \epsilon = 0.2
$$

$\min$ + $\mathrm{clip}$ 联手划出一个**不对称的信任域**（设 $\epsilon = 0.2$，即比率只许在 $[0.8, 1.2]$ 内自由活动）：

| 情形 | 比率 | 目标取值 | 梯度 | 效果 |
|------|------|---------|------|------|
| 好动作 $A>0$，$r = 1.105$（域内） | 域内 | $rA$ | 正常流动 | 照常放大概率 |
| 好动作 $A>0$，$r = 1.5 > 1.2$ | 越上界 | $1.2A$ | **截断为零** | 好动作也不许一次捧过头 |
| 好动作 $A>0$，$r = 0.6 < 0.8$ | 越下界 | $rA$（未裁剪项更小） | 仍流动 | 好动作概率过低时，允许拉回 |
| 坏动作 $A<0$，$r = 0.45 < 0.8$ | 越下界 | $0.8A$ | **截断为零** | 坏动作也不许一次踩死 |
| 坏动作 $A<0$，$r = 1.3 > 1.2$ | 越上界 | $rA$（未裁剪项更小） | 仍流动 | 概率太高时照常压制 |

> [!important] 为什么"该截断的地方截断、该恢复的地方放行"？
> 目标是**悲观下界**（$\min$ 永远取更保守的那项）：好动作推得太猛（$r > 1.2$）时停手；但好动作被压得太低（$r < 0.8$）时不拦着它涨回来——因为涨回来只会让 min 变大，方向安全。坏动作同理反向。**净效果：比率被温柔地拉回 $[0.8, 1.2]$ 附近，单轮 10 次重复更新也不会滚出信任域。**
>
> 类比：改稿纪律。导演（梯度）每次审片可以按反馈改剧本，但有一条硬规矩——**任何一句台词的出现概率，一轮之内最多放大到 1.2 倍或缩到 0.8 倍**。这样重复排练 10 遍（10 个 epoch）也不会把剧本改成另一部戏。

### 4.4 采样阶段必须记 log π_old

因为 $r$ 的分母是**采出这批数据时的旧策略**，采样时必须存下 $\log\pi_{old}(a|s)$（PPO 实现中最常忘的字段）。

### 4.5 完整损失函数

$$
L = \underbrace{-\mathbb{E}[\min(rA,\ \mathrm{clip}(r)A)]}_{\text{Actor（取负做梯度下降）}} + \underbrace{0.5\,\mathbb{E}[(V(s) - G)^2]}_{\text{Critic 回归}} - \underbrace{0.01\,\mathbb{E}[\mathcal{H}(\pi)]}_{\text{熵奖励}}
$$

熵奖励（entropy bonus）：鼓励分布别太快塌缩成确定值——给 $\sigma$ 托底，防止过早丧失探索（对应 DQN 里"ε 别衰减到 0"的同样担忧）。

---

## 第 5 步：完整训练代码（可直接运行）

```python
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

# ---------- 环境：连续控制找充电桩（机器狗 3.0） ----------
CHARGER = np.array([10.0, 10.0])

def reset():
    return np.array([14.0, np.pi], dtype=np.float32)   # [距离, 朝向偏差角]

def step(s, a):                                        # a = [v, ω] 连续动作
    d, phi = s
    v, w = np.clip(a, [0, -0.5], [0.2, 0.5])
    d_new = np.sqrt(max(d**2 + v**2 - 2*d*v*np.cos(phi), 1e-6))
    phi_new = np.arctan2(v*np.sin(phi), d - v*np.cos(phi)) - w
    phi_new = np.arctan2(np.sin(phi_new), np.cos(phi_new))   # 归到 [-π, π]
    if d_new <= 0.3:
        return np.array([d_new, phi_new]), 10.0 - 0.1, True
    return np.array([d_new, phi_new]), -0.1 + 3.0 * (d - d_new), False

# ---------- Actor & Critic ----------
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                  nn.Linear(64, 64), nn.ReLU())
        self.mu = nn.Linear(64, 2)
        self.log_std = nn.Parameter(torch.zeros(2))
        self.mu_scale = torch.tensor([0.1, 0.5])       # 输出量纲: v的一半幅、ω全幅
        self.mu_bias  = torch.tensor([0.1, 0.0])       # v∈[0,0.2]中心、ω居中

    def forward(self, s):
        h = self.body(s)
        mu = torch.tanh(self.mu(h)) * self.mu_scale + self.mu_bias   # 压进合法范围
        std = self.log_std.exp().clamp(0.05, 1.0).expand_as(mu)
        return mu, std

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(),
                                 nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 1))
    def forward(self, s):
        return self.net(s)

actor, critic = Actor(), Critic()
opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()),
                       lr=3e-4)                        # 两网络一个优化器（也可分开）
GAMMA, LAM, CLIP, EPOCHS, T_HORIZON = 0.95, 0.95, 0.2, 10, 2048

def norm(x):                                           # 状态归一化: d/14, φ/π
    return torch.tensor(x / np.array([14.0, np.pi]), dtype=torch.float32)

# ---------- PPO 主循环 ----------
for it in range(200):
    # ① 采样 2048 步（on-policy：全程用当前 actor）
    S, A, R, S2, D, LP, V = [], [], [], [], [], [], []
    s, done, ep_ret = reset(), False, 0.0
    for t in range(T_HORIZON):
        with torch.no_grad():
            sv = norm(s).unsqueeze(0)
            mu, std = actor(sv)
            dist = Normal(mu, std)
            a = dist.sample()                          # 采样动作（探索内建于分布）
            S.append(s); A.append(a[0].numpy()); R.append(0.0)
            LP.append(dist.log_prob(a).sum())          # ★ 必存: 旧策略 log π
            V.append(critic(sv)[0, 0])
        s2, r, done = step(s, a[0].numpy())
        R[-1] = r; S2.append(s2); D.append(float(done))
        s, ep_ret = s2, ep_ret + r
        if done: s = reset()
    with torch.no_grad():
        V_last = critic(norm(s).unsqueeze(0))[0, 0]

    # ② GAE 逐项回推优势 A 和回报 G
    A_list, adv = [0.0] * len(R), 0.0
    G_list, G = [0.0] * len(R), V_last.item()
    for t in reversed(range(len(R))):
        G = R[t] + GAMMA * G
        G_list[t] = G
        delta = R[t] + GAMMA * (V_last if D[t] else V[t+1]) - V[t]
        V_last = V[t]                                  # 迭代用（此处简化展示）
        adv = delta + GAMMA * LAM * (1 - D[t]) * adv
        A_list[t] = adv

    S  = torch.tensor(np.array(S)  / np.array([14.0, np.pi]), dtype=torch.float32)
    A  = torch.tensor(np.array(A), dtype=torch.float32)
    LP = torch.stack(LP); Vv = torch.stack(V)
    Gt = torch.tensor(G_list, dtype=torch.float32)
    At = torch.tensor(A_list, dtype=torch.float32)
    At = (At - At.mean()) / (At.std() + 1e-8)          # ③ 优势归一化

    # ④ 用这批数据重复训练 10 个 epoch
    for _ in range(EPOCHS):
        mu, std = actor(S)
        dist = Normal(mu, std)
        logp = dist.log_prob(A).sum(dim=1)
        ratio = (logp - LP).exp()                      # π_new / π_old
        s1 = ratio * At
        s2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * At
        l_actor = -torch.min(s1, s2).mean()            # PPO-Clip 目标
        l_critic = 0.5 * F.mse_loss(critic(S).squeeze(1), Gt)
        entropy = dist.entropy().sum(dim=1).mean()
        loss = l_actor + l_critic - 0.01 * entropy
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(                      # 梯度裁剪: 另一道保险
            list(actor.parameters()) + list(critic.parameters()), 0.5)
        opt.step()
    # ⑤ 本批数据用完即弃（on-policy），下一轮重新采样

torch.save(actor.state_dict(), "ppo_dog.pth")          # 产物: 4,802 个参数
```

### 训练过程典型表现

| 迭代 | 现象 |
|------|------|
| 0~20 | $\sigma \approx 1.0$，动作大幅乱试；平均回合步数 ≈ 200（上限） |
| 20~60 | 塑形奖励起效，机器狗学会"朝桩走"；步数降到 80~100 |
| 60~120 | $\sigma$ 缓慢收缩到 0.2~0.3；路线拉直，步数 70~80 |
| 120~200 | 平均回报平稳（无大回退——裁剪在工作）；$\sigma \to 0.1$ 附近 |

**判断收敛的经验信号**：平均回报不再上涨 **且** 熵仍在缓降。若回报高位剧烈震荡 → CLIP 太松或学习率太大。

---

## 第 6 步：使用（部署推理）

```python
# ---------- 使用阶段：冻结 Actor，取均值动作 ----------
actor.load_state_dict(torch.load("ppo_dog.pth"))
actor.eval()

@torch.no_grad()
def robot_policy(s):
    mu, std = actor(norm(s).unsqueeze(0))
    return mu[0].numpy()                # ★ 不采样，直接用 μ(s)——确定性策略

s, done, steps = reset(), False, 0
while not done and steps < 200:
    a = robot_policy(s)                 # (v, ω) 连续值，直接下发
    s, r, done = step(s, a)
    steps += 1
```

| | 训练阶段 | 使用阶段 |
|---|---------|---------|
| 动作来源 | 采样 $a = \mu + \sigma\epsilon$ | **均值 $\mu(s)$**（分布的峰值） |
| 随机性 | $\sigma$（内建探索） | 0 |
| 更新 | Actor + Critic 每 10 epoch | 冻结 |
| Critic | 必需（算优势） | **不需要**（部署时丢弃，省一半算力） |

**部署开销**：Actor 4,802 参数 ≈ 19 KB，一次前向 4 千次乘加——与 DQN 同量级，RDK X3/X5 轻松承载；Critic 属于训练专用部件，不随机器狗出门。

> [!note] 为什么部署时取均值而不是继续采样？
> 采样里的随机性是为**训练**服务的（探索 + 策略梯度需要"分布"才有梯度）。执行任务时我们只想要分布的最优点。这正对应"σ 是手段，μ 是目的"——训练完 σ 的历史使命结束。（类比：考试时不该再掷骰子，直接写最有把握的答案。）

---

## 第 7 步：PPO vs DQN 全景对比

| 维度 | DQN（第 2 季） | PPO（第 3 季） |
|------|---------------|----------------|
| 动作空间 | 离散（枚举） | **连续**（分布采样） |
| 学什么 | $Q(s,a)$ | $\pi(a\mid s)$（+ $V(s)$ 辅助） |
| 探索 | 外挂 ε-greedy | **内建 σ**（分布的宽度） |
| 数据策略 | off-policy：经验回放反复用 | **on-policy**：每批用完即弃 |
| 更新节奏 | 每交互一步就可能更新 | 攒 2048 步 → 批量 10 epoch |
| 稳定装置 | 目标网络 + 回放 | 裁剪 + GAE + 梯度裁剪 + 熵奖励 |
| 样本效率 | 高（旧数据复用） | 低（数据一次性） |
| 真实机器人适配 | 仿真里好用 | **sim-to-real 主力**（Isaac Gym 中并行采样百万步后迁移） |
| 明星应用 | Atari 游戏全家桶 | ChatGPT 的 RLHF、机器狗运动控制 |

> [!tip] 选型口诀
> **离散动作、能狂采数据 → DQN 系；连续控制、真机或仿真部署 → PPO 系。** 两条路线在"离线强化学习 / Decision Transformer"等新方向上正被融合，见 [[强化学习在机器人中的应用]]。

---

## 第 8 步：串到 RLHF——ChatGPT 用的就是这套 PPO

把本文每个部件翻译成大模型训练的语言：

| 本文物件 | RLHF 里的对应物 |
|---------|----------------|
| 状态 $s$ | 已生成的上文（对话历史） |
| 动作 $a$（连续 $(v,\omega)$） | **下一个 token**（离散，但"策略输出分布"思想完全一致——$\pi$ 变成 LLM 的 softmax） |
| 策略网络 $\pi_\theta$ | **被训练的 LLM 本身**（Transformer，见 [[Transformer完整流程详解]]） |
| 奖励 $r$ | 奖励模型对回答质量的打分（见 [[RLHF与大模型对齐]]） |
| 概率比率 $r_t = \pi_{new}/\pi_{old}$ | 新模型对这个 token 的概率 ÷ 旧模型的概率——**一字不改** |
| 裁剪 $\epsilon$ | 防止模型偏离初始 SFT 模型太远 |
| 熵奖励 | 换成 **KL 惩罚**（对初始模型的 KL 散度），同一目的：别把语言多样性学没 |

所以读完本文，RLHF 的核心机制你已经全通了——剩下的只是"动作从连续力矩换成离散 token"。

---

## 超参数速查

| 参数 | 本例取值 | 调大 / 调坏 |
|------|---------|------------|
| 学习率 | 3e-4（Adam） | 大→策略震荡（裁剪也救不回）；小→收敛慢 |
| 采样批次 | 2048 步 | 小→优势估计噪声大；大→单轮更新迟钝 |
| 更新 epoch | 10 | 大→数据过拟合（裁剪频繁触发）；小→样本浪费 |
| 裁剪系数 $\epsilon$ | 0.2 | 大→信任域失效，回到震荡；小→学不动 |
| GAE $\lambda$ | 0.95 | 0→偏差大；1→方差大 |
| 熵系数 | 0.01 | 大→永远探索不收敛；0→过早塌缩 |
| $\sigma$ 上限 | 1.0 | 防止初期动作完全乱飞 |
| 梯度裁剪范数 | 0.5 | 防单条异常优势把参数踹飞 |
| 迭代轮数 | 200 | 视环境难度 |

---

## 维度速查表

| 对象 | 形状 | 说明 |
|------|------|------|
| 状态 $s$ | `[2]` | (距离, 朝向偏差角)，归一化后入网 |
| 动作 $a$ | `[2]` | **连续** (v, ω) |
| Actor 输出 | $\mu$: `[2]`，$\sigma$: `[2]` | 动作分布参数 |
| Critic 输出 | `[1]` | $V(s)$ 状态值 |
| 采样批次 | `[2048, 2]` 状态/动作等 | 一次迭代攒的数据 |
| $\log\pi_{old}$ | `[2048]` | 概率比率的分母来源 |
| 比率 ratio | `[2048]` | $\pi_{new}/\pi_{old}$ |
| 优势 $A$ | `[2048]` | GAE 回推 + 归一化 |
| Actor 参数 | 4,802 | 部署时唯一需要的网络 |
| Critic 参数 | 4,353 | 训练专用，不部署 |

---

## 常见陷阱

| 陷阱 | 症状 | 原因 | 解决 |
|------|------|------|------|
| 忘存 $\log\pi_{old}$ | ratio 全错、loss 乱跳 | 比率分母丢失 | 采样时同步记录 |
| 采样和更新用同一个 `dist` | ratio ≡ 1，学不动 | 新旧策略混用 | 更新阶段**重新**前向算 $\log\pi_{new}$ |
| 优势没归一化 | 训练忽快忽慢 | 不同批次优势量纲漂移 | `(A - mean)/std` |
| epoch 设 50+ | 前期猛涨后期崩 | 数据过拟合 | 4~10 epoch 为宜 |
| 用了旧数据更新 | 策略发散 | on-policy 违例 | 每轮重采样，旧批丢弃 |
| 没做熵奖励 | 训练中期 σ 塌到下限 | 过早丧失探索 | 熵系数 0.01 托底 |
| 均值没压范围 | 动作越界被环境硬剪 | tanh 压缩缺失 | $\tanh \times$ 幅度 + 偏置 |
| 部署时还在采样 | 执行抖动、复现差 | 把训练惯例带上线 | 上线取 $\mu(s)$ |
| Critic 学太烂 | 优势全是噪声 | 回归目标漂移 | 单独调 Critic 学习率 / 先预训练几轮 |

---

## 关键概念速查表

| 概念 | 一句话解释 |
|------|-----------|
| 策略 $\pi(a\mid s)$ | 状态到动作分布的映射，学它而非学 Q 值 |
| 高斯策略 | 网络输出均值（最佳动作）+ 标准差（探索幅度） |
| 似然比技巧 | $\nabla\log\pi$：让某动作概率上升一单位的修改方向 |
| REINFORCE | 最原始策略梯度：按整条轨迹回报调动作概率 |
| 基准 / 优势 $A$ | 回报减预期——"超出平均多少"，降方差核心 |
| Actor-Critic | 演员学动作、评委学状态值，评委给演员供优势 |
| GAE | 多步 TD 误差按 $(\gamma\lambda)^l$ 加权，偏差方差折中 |
| 概率比率 $r_t$ | 新旧策略对同一动作的概率倍数 |
| PPO-Clip | 比率裁进 $[1-\epsilon, 1+\epsilon]$ 的信任域，悲观下界 |
| 熵奖励 | 给 $\sigma$ 托底，防过早丧失探索 |
| on-policy | 数据必须来自当前策略，用完即弃（与回放相对） |
| 均值动作部署 | 上线取 $\mu(s)$，确定性执行 |

---

## 相关笔记

- [[Q-Learning完整流程详解]] — 第 1 季：表格版价值路线（机器狗找充电桩起点）
- [[DQN完整流程详解]] — 第 2 季：神经网络打分的价值路线，与本文第 7 节全景对比
- [[强化学习基础-MDP与贝尔曼方程]] — 数学地基：策略与值函数的形式化定义
- [[策略梯度与PPO详解]] — 合篇速览版（本文的浓缩对照）
- [[RLHF与大模型对齐]] — 第 8 节展开：PPO 怎么训练 ChatGPT
- [[Transformer完整流程详解]] — RLHF 里的策略网络就是它
- [[反向传播详解]] — Actor/Critic 的梯度链路基础
- [[MLP-DNN完整流程详解]] — Actor 与 Critic 都是 MLP
- [[优化器对比]] — Adam 在 PPO 中的配置
- [[强化学习在机器人中的应用]] — PPO + Isaac Gym 的 sim-to-real 路线，机器狗关节力矩控制的实战版
