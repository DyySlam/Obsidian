---
tags:
  - 深度学习
  - 强化学习
  - Q-Learning
  - DQN
  - PyTorch
created: 2026-08-14
aliases:
  - Q学习
  - Deep Q-Network
  - 深度Q网络
  - 经验回放
---

# Q-Learning 与 DQN 完整流程详解

> [!abstract] 概述
> Q-Learning 是最经典的强化学习算法之一，用一个表格记录"在状态 $s$ 做动作 $a$ 有多好"。当状态空间太大（如游戏画面像素），表格存不下时，DQN 用**神经网络**替代表格——这就是深度学习与强化学习的第一次成功结合。
>
> 本文从 Q-Learning 的表格版本讲起，再到 DQN 的三大创新（经验回放、目标网络、$\epsilon$-greedy），配 PyTorch 代码和维度变化，完整拆解从交互到更新的全流程。

---

## 流程总览

```mermaid
flowchart TD
    S0["第0步: 初始化<br/>Q网络 + 目标网络 + 回放缓冲区"] --> S1

    subgraph S1["训练循环"]
        E1["ε-greedy 选动作<br/>与环境交互"] --> E2["存储经验<br/>(s,a,r,s') → 回放缓冲区"]
        E2 --> E3["随机采样 mini-batch"]
        E3 --> E4["计算目标 Q 值<br/>y = r + γ·max Q_target(s')"]
        E4 --> E5["计算损失<br/>L = (y - Q(s,a))²"]
        E5 --> E6["反向传播 + 更新 Q 网络"]
        E6 --> E7["定期同步<br/>Q_target ← Q"]
        E7 -->|继续训练| E1
    end

    S1 -->|收敛| S2["训练完成<br/>Q 网络可用于决策"]

    style S0 fill:#e1f5fe
    style E1 fill:#e8f5e9
    style E2 fill:#fff3e0
    style E3 fill:#fff3e0
    style E4 fill:#f3e5f5
    style E5 fill:#fce4ec
    style E6 fill:#fce4ec
    style E7 fill:#f3e5f5
    style S2 fill:#c8e6c9
```

> [!tip] DQN 的核心思想
> 用神经网络近似 $Q(s, a)$，输入状态 $s$，输出所有动作的 Q 值。训练时让网络的预测 Q 值逼近"即时奖励 + 下一状态的最大 Q 值"——这就是时序差分学习。

---

## 第 1 步：Q-Learning 表格版本

### 1.1 Q 表

Q-Learning 维护一个表格，记录每个状态-动作对的价值：

| 状态 \ 动作 | 左移 | 右移 | 跳跃 |
|-------------|------|------|------|
| $s_1$（悬崖边） | -10 | 0.5 | -1 |
| $s_2$（平地） | 0.3 | 0.8 | 0.6 |
| $s_3$（终点前） | 0.1 | 1.0 | 0.9 |

### 1.2 Q-Learning 更新公式

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ \underbrace{r_t + \gamma \max_{a} Q(s_{t+1}, a)}_{\text{TD 目标}} - \underbrace{Q(s_t, a_t)}_{\text{当前估计}} \right]$$

| 符号 | 含义 |
|------|------|
| $\alpha$ | 学习率，控制每次更新的幅度 |
| $r_t$ | 即时奖励 |
| $\gamma \max_a Q(s_{t+1}, a)$ | 下一状态最优价值的折扣 |
| 方括号整体 | **TD 误差**（Temporal Difference Error） |

> [!example] 类比：调整考试策略
> 你预估某道题用 10 分钟能拿 8 分（当前 Q 值）。实际做了之后发现只花了 5 分钟拿了 9 分（TD 目标 = 9），说明你低估了——下次应该更倾向做这道题（Q 值上调）。TD 误差 = 9 - 8 = +1，告诉你要调高估值。

### 1.3 为什么是 off-policy？

Q-Learning 是 **off-policy**（离策略）：更新 Q 值时用的是 $\max_a Q$（最优策略），但实际交互时用的是 $\epsilon$-greedy（探索策略）。**学习的目标和行动的策略不同**。

> [!note] on-policy vs off-policy
> - **on-policy**：用当前策略收集数据，再用同一策略评估更新（如 PPO）
> - **off-policy**：可以用旧策略收集的数据来更新当前策略（如 Q-Learning, DQN）
>
> off-policy 的优势是可以**复用旧数据**（经验回放），数据效率更高。

---

## 第 2 步：DQN 的三大创新

### 2.1 神经网络替代 Q 表

当状态空间很大（如 Atari 游戏的 $84 \times 84 \times 4$ 像素输入），Q 表根本存不下。DQN 用神经网络近似 Q 函数：

$$Q_\theta(s, a) \approx Q^*(s, a)$$

**网络结构**：输入状态 $s$，输出所有动作的 Q 值向量 $[Q(s, a_1), Q(s, a_2), \ldots, Q(s, a_n)]$

| 组件 | 维度（Atari 示例） | 说明 |
|------|---------------------|------|
| 输入 $s$ | $[4, 84, 84]$ | 4 帧灰度图堆叠 |
| CNN 主干 | — | 提取视觉特征 |
| 特征向量 | $[512]$ | 展平后的特征 |
| Q 值输出 | $[n_{actions}]$ | 如 4 或 18 个动作 |

### 2.2 经验回放（Experience Replay）

> [!important] 为什么需要经验回放？
> 如果用最新交互数据连续训练，两个问题：
> 1. **数据高度相关**：连续的 $(s, a, r, s')$ 之间强相关，神经网络会过拟合到最近的经验
> 2. **数据浪费**：用完就丢，一条经验只用一次

**做法**：维护一个缓冲区 $D$，存储经验 $(s_t, a_t, r_t, s_{t+1})$。训练时从 $D$ 中**随机采样** mini-batch。

| 属性 | 值 |
|------|-----|
| 缓冲区大小 | 通常 $10^5 \sim 10^6$ |
| 存储内容 | $(s, a, r, s', \text{done})$ 五元组 |
| 采样方式 | 均匀随机采样 |
| 采样大小 | mini-batch，如 32 或 64 |

```python
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (torch.stack(states), torch.tensor(actions),
                torch.tensor(rewards, dtype=torch.float32),
                torch.stack(next_states), torch.tensor(dones, dtype=torch.float32))

    def __len__(self):
        return len(self.buffer)
```

> [!example] 类比：错题本
> 每次做错的题记到错题本上（存储经验）。复习时不是按顺序复习最近做错的，而是**随机翻**错题本（随机采样）——这样不会只记住最近几道题，而是全面复习所有犯过的错。

### 2.3 目标网络（Target Network）

> [!important] 为什么需要目标网络？
> 没有 Target Network 时，更新公式是：
>
> $$L = \left( r + \gamma \max_a Q_\theta(s', a) - Q_\theta(s, a) \right)^2$$
>
> 问题：$Q_\theta(s', a)$ 和 $Q_\theta(s, a)$ 用的是**同一个网络**。更新 $\theta$ 会让两者同时变——**追逐一个移动的靶子**，训练极不稳定。

**做法**：维护两个网络：
- **Q 网络**（Online Network）：每步更新
- **目标网络**（Target Network）：定期从 Q 网络复制参数

$$y = r + \gamma \max_a Q_{\theta^-}(s', a) \quad \text{（用目标网络计算，固定靶子）}$$

| 网络 | 更新频率 | 用途 |
|------|----------|------|
| Q 网络 $\theta$ | 每步 | 前向计算 $Q_\theta(s, a)$ |
| 目标网络 $\theta^-$ | 每 $N$ 步（如 1000） | 计算 TD 目标 $y$ |

```python
# 定期同步目标网络
if step % target_update_freq == 0:
    target_net.load_state_dict(q_net.state_dict())
```

> [!example] 类比：考试评分
> 如果老师边改你的卷子边修改标准答案（Q 网络同时充当预测和目标），你会无所适从。目标网络就像"锁定一份标准答案"——先用固定标准打分，过一段时间再更新标准。

---

## 第 3 步：完整训练流程（含维度）

以 CartPole（推车平衡杆）为例，这是一个经典的 RL 入门任务。

### 3.1 环境参数

| 配置项 | 值 | 说明 |
|--------|-----|------|
| 状态维度 | 4 | 小车位置、速度、杆角度、角速度 |
| 动作数 | 2 | 左推、右推 |
| 隐藏层 | $[128, 128]$ | 两层全连接 |
| 学习率 $\alpha$ | $0.0005$ | Adam 优化器 |
| 折扣 $\gamma$ | $0.99$ | 远视 |
| $\epsilon$ 初始 | $1.0$ | 完全随机探索 |
| $\epsilon$ 衰减 | $0.995$ | 每轮 ×0.995 |
| $\epsilon$ 最小 | $0.05$ | 保留 5% 探索 |
| 回放缓冲区 | $10000$ | 存储 1 万条经验 |
| mini-batch | $64$ | 每次采 64 条训练 |
| 目标网络同步 | $500$ 步 | 每 500 步同步一次 |

### 3.2 网络结构

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class QNetwork(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # 4 → 128
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # 128 → 128
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)  # 128 → 2
        )

    def forward(self, x):
        return self.net(x)  # 输出 [batch, 2] 的 Q 值
```

### 3.3 维度变化速查

| 步骤 | 形状 | 说明 |
|------|------|------|
| 状态 $s$ | $[4]$ | 4 维连续状态 |
| Q 网络输入 | $[64, 4]$ | batch=64 |
| 隐藏层 1 | $[64, 128]$ | ReLU |
| 隐藏层 2 | $[64, 128]$ | ReLU |
| Q 值输出 | $[64, 2]$ | 每个状态 2 个动作的 Q 值 |
| 选动作 | $[64, 1]$ | gather 对应动作的 Q 值 |
| TD 目标 | $[64]$ | $r + \gamma \max Q_{target}(s')$ |

### 3.4 完整训练循环

```python
class DQNAgent:
    def __init__(self, state_dim=4, action_dim=2, lr=5e-4, gamma=0.99):
        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())  # 初始同步
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(10000)
        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.action_dim = action_dim
        self.step_count = 0

    def select_action(self, state):
        """ε-greedy 选动作"""
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)  # 探索
        with torch.no_grad():
            q_values = self.q_net(state.unsqueeze(0))  # [1, 2]
            return q_values.argmax(dim=1).item()       # 利用

    def train(self, batch_size=64):
        """从回放缓冲区采样训练"""
        if len(self.buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        # 1. 当前 Q 值: Q_θ(s, a)
        q_values = self.q_net(states)                   # [64, 2]
        q_sa = q_values.gather(1, actions.unsqueeze(1)) # [64, 1] 取对应动作的 Q

        # 2. 目标 Q 值: y = r + γ·max Q_target(s')
        with torch.no_grad():
            next_q = self.target_net(next_states)       # [64, 2]
            max_next_q = next_q.max(dim=1)[0]            # [64]
            td_target = rewards + self.gamma * max_next_q * (1 - dones)  # [64]

        # 3. 损失: MSE
        loss = nn.functional.mse_loss(q_sa.squeeze(1), td_target)

        # 4. 反向传播 + 更新
        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（防止爆炸）
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # 5. ε 衰减
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # 6. 定期同步目标网络
        self.step_count += 1
        if self.step_count % 500 == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()
```

### 3.5 损失函数与反向传播

DQN 的损失函数是 **MSE**（均方误差）：

$$L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \left( y_i - Q_\theta(s_i, a_i) \right)^2$$

其中 TD 目标 $y_i = r_i + \gamma \max_a Q_{\theta^-}(s'_i, a)$ 用目标网络计算（`torch.no_grad()`，不参与梯度）。

```mermaid
flowchart LR
    S["状态 s"] --> QNET["Q 网络<br/>Q_θ(s,a)"]
    QNET --> QSA["Q(s,a) 预测值"]
    SN["下一状态 s'"] --> TNET["目标网络<br/>Q_θ⁻(s',a)"]
    TNET --> MAXQ["max Q(s',a)"]
    R["奖励 r"] --> TD["TD 目标<br/>y = r + γ·maxQ"]
    MAXQ --> TD
    TD --> LOSS["Loss = (y - Q)²"]
    QSA --> LOSS
    LOSS --> BACK["反向传播<br/>∇_θ L"]
    BACK --> UPDATE["更新 θ<br/>θ ← θ - α·∇_θ L"]

    style QNET fill:#e1f5fe
    style TNET fill:#f3e5f5
    style TD fill:#fff3e0
    style LOSS fill:#fce4ec
    style BACK fill:#e8f5e9
```

> [!important] 梯度只流过 Q 网络
> TD 目标 $y$ 中的 $Q_{\theta^-}$ 用 `torch.no_grad()` 包裹——**梯度不流过目标网络**。只有 Q 网络的参数 $\theta$ 被更新，目标网络参数 $\theta^-$ 只是定期复制。

---

## 第 4 步：DQN 的参数汇总

| 组件 | 参数 | 形状 | 参数量 |
|------|------|------|--------|
| **Q 网络** | $W_1$ | $[4, 128]$ | 512 |
| | $b_1$ | $[128]$ | 128 |
| | $W_2$ | $[128, 128]$ | 16,384 |
| | $b_2$ | $[128]$ | 128 |
| | $W_3$ | $[128, 2]$ | 256 |
| | $b_3$ | $[2]$ | 2 |
| **目标网络** | 同上（复制） | — | 17,410 |
| **合计** | | | **34,820** |

> [!note] 目标网络不增加可学习参数
> 目标网络是 Q 网络的**副本**，不独立训练。可学习参数只有 Q 网络的 17,410 个。经验回放缓冲区存储的是数据，不是参数。

---

## 第 5 步：DQN 的常见问题与改进

### 5.1 Q 值过估计

DQN 的 $\max_a Q$ 操作会系统性地**高估**动作价值——因为 max 会选到因噪声而偏高的 Q 值。

**解决方案：Double DQN**

用 Q 网络选动作，用目标网络评估价值：

$$y = r + \gamma Q_{\theta^-}\left(s', \arg\max_a Q_\theta(s', a)\right)$$

```python
# Double DQN: 用 q_net 选动作，用 target_net 评估
next_actions = self.q_net(next_states).argmax(dim=1)           # [64] Q网络选动作
next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1))  # [64,1] 目标网络评估
td_target = rewards + self.gamma * next_q.squeeze(1) * (1 - dones)
```

### 5.2 Rainbow DQN：六大改进汇总

| 改进 | 解决什么问题 | 核心做法 |
|------|-------------|----------|
| **Double DQN** | Q 值过估计 | 分离动作选择和价值评估 |
| **Dueling DQN** | 大量动作价值相近时学习慢 | Q(s,a) = V(s) + A(s,a) - mean(A) |
| **Prioritized Replay** | 重要经验被淹没 | 按 TD 误差大小优先采样 |
| **Noisy Net** | ε-greedy 探索不够智能 | 在权重上加可学习噪声 |
| **Distributional RL** | 只学期望值丢失分布信息 | 学习 Q 值的分布而非期望 |
| **Multi-step Return** | 单步 TD 偏差大 | 用 n 步回报替代单步 |

---

## DQN vs 策略梯度：何时用哪个？

| 维度 | DQN（价值型） | PPO（策略型） |
|------|---------------|----------------|
| 动作空间 | 离散 | 离散 + 连续 |
| 输出 | Q 值（每个动作一个值） | 动作概率分布 |
| 数据效率 | 高（off-policy，可复用旧数据） | 低（on-policy，用完即弃） |
| 训练稳定性 | 不稳定（需 target network 等 trick） | 较稳定（裁剪机制） |
| 适合任务 | Atari 游戏、棋类 | 机器人控制、连续控制 |
| 代表应用 | DeepMind Atari | OpenAI Five, 机器人运动 |

> [!tip] 简单决策规则
> - 动作是离散的（选 A/B/C） → 先试 DQN
> - 动作是连续的（如关节角度 0~360°） → 用 PPO/SAC
> - 需要快速收敛且数据少 → DQN（off-policy 数据效率高）
> - 需要稳定训练 → PPO

---

## 下一步学习

- [[Q-Learning完整流程详解]] — 表格版 Q-Learning 的独立详解：机器狗找充电桩全程数值验算，本文的前置阅读
- [[DQN完整流程详解]] — DQN 的独立详解：连续世界找充电桩，致命三重奏、经验回放、目标网络、像素版 DQN 全程数值拆解
- [[强化学习基础-MDP与贝尔曼方程]] — Q-Learning 的数学基础：MDP 和贝尔曼方程
- [[策略梯度与PPO详解]] — 策略型 RL 的代表，处理连续动作空间
- [[RLHF与大模型对齐]] — DQN 思想如何迁移到大模型训练
- [[反向传播详解]] — DQN 中的 Q 网络也靠反向传播更新
- [[MLP-DNN完整流程详解]] — Q 网络本质上就是一个 MLP
