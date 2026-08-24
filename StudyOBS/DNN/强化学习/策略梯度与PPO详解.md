---
tags:
  - 深度学习
  - 强化学习
  - 策略梯度
  - PPO
  - Actor-Critic
  - PyTorch
created: 2026-08-14
aliases:
  - Policy Gradient
  - REINFORCE
  - 近端策略优化
  - GAE
---

# 策略梯度与 PPO 详解

> [!abstract] 概述
> Q-Learning/DQN 解决了离散动作问题，但机器人控制需要连续动作空间（关节角度 0~360°）。策略梯度方法直接优化策略 $\pi_\theta(a|s)$，天然支持连续动作。PPO 是目前工业界和学术界最主流的策略优化算法——OpenAI Five、机器人运动控制、大模型 RLHF 都在用它。
>
> 本文从最基础的 REINFORCE 讲到 Actor-Critic，再到 PPO 的裁剪目标，配 PyTorch 代码和维度拆解。

---

## 流程总览

```mermaid
flowchart TD
    S0["初始化<br/>Actor π_θ + Critic V_φ"] --> S1

    subgraph S1["PPO 训练循环"]
        C1["用旧策略 π_old 收集轨迹<br/>(s,a,r,s') × N 步"] --> C2["计算 GAE 优势 Â_t"]
        C2 --> C3["计算概率比率<br/>r_t = π_new(a|s) / π_old(a|s)"]
        C3 --> C4["计算裁剪目标<br/>L = min(r·Â, clip(r)·Â)"]
        C4 --> C5["Actor 更新 θ<br/>最大化 L"]
        C4 --> C6["Critic 更新 φ<br/>最小ize (V(s) - R_t)²"]
        C5 --> C7["检查 KL 散度<br/>过大则提前停止"]
        C7 --> C8["更新旧策略<br/>π_old ← π_new"]
        C8 -->|继续| C1
    end

    S1 -->|收敛| S2["训练完成"]

    style S0 fill:#e1f5fe
    style C1 fill:#e8f5e9
    style C2 fill:#fff3e0
    style C3 fill:#f3e5f5
    style C4 fill:#f3e5f5
    style C5 fill:#fce4ec
    style C6 fill:#fce4ec
    style C7 fill:#fff3e0
    style C8 fill:#f3e5f5
    style S2 fill:#c8e6c9
```

> [!tip] PPO 的核心思想
> 每次用旧策略收集数据后，允许策略更新，但**不能更新太大**——用裁剪机制把新旧策略的概率比率限制在 $[1-\epsilon, 1+\epsilon]$ 范围内。就像你调整学习计划时，每次只做小幅改动，防止走极端。

---

## 第 1 步：为什么需要策略梯度？

### DQN 的局限

| 问题 | 说明 |
|------|------|
| 离散动作 | DQN 输出每个动作的 Q 值，连续动作空间有无限个动作，无法枚举 |
| 确定性策略 | DQN 总选 Q 最大的动作，但有时随机策略更好（如石头剪刀布） |
| 训练不稳定 | 神经网络近似 Q 函数容易发散 |

### 策略梯度的思路

不学 Q 值，直接用神经网络参数化策略 $\pi_\theta(a|s)$：

| 输入 | 输出 |
|------|------|
| 状态 $s$ | 动作概率分布 $\pi_\theta(a\|s)$ |

- 离散动作 → 输出类别概率（Softmax）
- 连续动作 → 输出高斯分布的均值和方差

> [!example] 类比：考试策略
> DQN 像先算每道题的"期望分数"，然后选分最高的。策略梯度像直接训练你的"答题风格"——遇到什么题就以什么概率选什么策略。风格好了，整体分数自然高。

---

## 第 2 步：REINFORCE 算法

### 2.1 策略梯度定理

目标：最大化期望回报 $J(\theta)$：

$$J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \sum_{t=0}^{T} \gamma^t r_t \right]$$

策略梯度定理告诉我们梯度怎么算：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot G_t \right]$$

| 部分 | 含义 |
|------|------|
| $\nabla_\theta \log \pi_\theta(a_t \| s_t)$ | 策略对参数的梯度——"怎么调参数才能增加这个动作的概率" |
| $G_t$ | 回报——"这个动作最终带来了多少奖励" |
| 乘积 | 奖励高的动作 → 增大概率；奖励低的动作 → 减小概率 |

> [!important] 直觉理解
> - 如果一个动作最终带来了好结果（$G_t > 0$），就增大它被选中的概率
> - 如果带来了坏结果（$G_t < 0$），就减小它的概率
> - $G_t$ 像"信用评分"，给每个动作打分

### 2.2 REINFORCE 完整流程

```python
class PolicyNet(nn.Module):
    """离散动作的策略网络"""
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)  # 输出动作概率
        )

    def forward(self, x):
        return self.net(x)

# REINFORCE 训练循环
def reinforce_train(env, policy, optimizer, gamma=0.99, num_episodes=1000):
    for episode in range(num_episodes):
        # 1. 收集一整条轨迹
        trajectory = []
        state = env.reset()
        done = False
        while not done:
            probs = policy(torch.FloatTensor(state))
            action = torch.multinomial(probs, 1).item()  # 按概率采样
            next_state, reward, done, _ = env.step(action)
            trajectory.append((state, action, reward))
            state = next_state

        # 2. 计算每步的回报 G_t（从后往前算）
        returns = []
        G = 0
        for r in reversed(trajectory):
            reward = r[2]
            G = reward + gamma * G  # G_t = r_t + γ·G_{t+1}
            returns.insert(0, G)
        returns = torch.tensor(returns)

        # 3. 计算策略梯度并更新
        policy_loss = 0
        for (state, action, _), G in zip(trajectory, returns):
            probs = policy(torch.FloatTensor(state))
            log_prob = torch.log(probs[action])
            policy_loss += -log_prob * G  # 最大化 → 取负号最小化

        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()
```

### 2.3 REINFORCE 的问题

| 问题 | 原因 | 后果 |
|------|------|------|
| **方差大** | $G_t$ 是整条轨迹的累积奖励，波动剧烈 | 训练不稳定，收敛慢 |
| **信用分配难** | 一条轨迹中好的动作和坏的动作混在一起 | 好动作可能被坏动作拖累 |
| **on-policy** | 必须用当前策略收集数据 | 数据用完即弃，效率低 |

---

## 第 3 步：Actor-Critic 架构

### 3.1 用 Critic 降低方差

引入一个价值网络 $V_\phi(s)$ 评估状态好坏，用**优势函数**替代原始回报 $G_t$：

$$\hat{A}_t = G_t - V_\phi(s_t)$$

| 组件 | 角色 | 类比 |
|------|------|------|
| **Actor** $\pi_\theta$ | 出动作 | 运动员 |
| **Critic** $V_\phi$ | 评估状态好坏 | 教练评分 |

> [!important] 优势函数的直觉
> 原始 REINFORCE 用 $G_t$ 告诉策略"这个动作最终得了多少分"。但这个分可能很高只是因为起点好（状态好）。
>
> 优势函数 $\hat{A} = G - V$ 的意思是："**比预期多了多少**"——如果做了动作后实际回报 $G$ 比教练预估的 $V$ 高，说明这个动作好；否则不好。减去基线 $V$ 后，方差大幅降低。

### 3.2 TD 优势（更常用）

不需要等整条轨迹结束，用单步 TD 估计：

$$\hat{A}_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t) = \delta_t$$

$$\text{Actor 损失} = -\log \pi_\theta(a_t | s_t) \cdot \hat{A}_t$$

$$\text{Critic 损失} = (r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t))^2 = \delta_t^2$$

```python
class ActorCritic(nn.Module):
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=128):
        super().__init__()
        # 共享特征提取
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        # Actor 头：输出动作概率
        self.actor = nn.Linear(hidden_dim, action_dim)
        # Critic 头：输出状态价值
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        feat = self.feature(x)
        probs = F.softmax(self.actor(feat), dim=-1)
        value = self.critic(feat)
        return probs, value
```

---

## 第 4 步：PPO（Proximal Policy Optimization）

### 4.1 PPO 解决什么问题？

REINFORCE 和 Actor-Critic 是 on-policy：每次策略更新后旧数据就失效了。为了提高数据利用率，PPO **允许多次复用同一批数据**，但限制更新幅度——防止"走太远"。

### 4.2 概率比率

$$r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{old}}(a_t | s_t)}$$

| $r_t$ 值 | 含义 |
|-----------|------|
| 1 | 新旧策略完全相同 |
| > 1 | 新策略更倾向选这个动作 |
| < 1 | 新策略更不倾向选这个动作 |

### 4.3 裁剪目标函数

$$L^{CLIP}(\theta) = \mathbb{E}\left[\min\left(r_t(\theta) \hat{A}_t, \; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]$$

**裁剪逻辑**：

| 情况 | 优势 $\hat{A}_t$ | 比率 $r_t$ | 裁剪效果 |
|------|-------------------|------------|----------|
| 动作好 | > 0 | 增大 | 限制在 $1+\epsilon$，不让概率涨太多 |
| 动作差 | < 0 | 减小 | 限制在 $1-\epsilon$，不让概率降太多 |
| 动作一般 | ≈ 0 | 任意 | 影响很小（乘以接近 0 的值） |

> [!example] 类比：渐进式调整
> 你在训练一只机械狗，每次只允许微调步态参数的 20%（$\epsilon = 0.2$）。如果一次调太多，狗可能直接摔倒——之前的经验就白费了。PPO 的裁剪就是这个"每次只微调一点"的约束。

```mermaid
graph LR
    subgraph 裁剪示意
        A["r = 1.5, Â = +2<br/>好动作，新策略更倾向"] --> CA["clip(1.5, 0.8, 1.2) = 1.2<br/>限制增长幅度"]
        B["r = 0.5, Â = -2<br/>差动作，新策略更不倾向"] --> CB["clip(0.5, 0.8, 1.2) = 0.8<br/>限制降低幅度"]
        C["r = 1.1, Â = 0.01<br/>一般动作"] --> CC["min(0.011, 0.012) = 0.011<br/>影响很小"]
    end

    style CA fill:#e8f5e9
    style CB fill:#fce4ec
    style CC fill:#fff3e0
```

### 4.4 GAE（广义优势估计）

GAE 在单步 TD（低方差高偏差）和 Monte Carlo（高方差低偏差）之间做平衡：

$$\hat{A}_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

其中 TD 误差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$

| $\lambda$ 值 | 退化为 | 特点 |
|-------------|--------|------|
| 0 | 单步 TD $\delta_t$ | 低方差，高偏差 |
| 1 | Monte Carlo $G_t - V(s_t)$ | 高方差，低偏差 |
| 0.95（常用） | 平衡 | 兼顾两者 |

```python
def compute_gae(rewards, values, next_value, gamma=0.99, lam=0.95):
    """计算 GAE 优势"""
    advantages = []
    gae = 0
    values = values + [next_value]
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        gae = delta + gamma * lam * gae
        advantages.insert(0, gae)
    return advantages
```

### 4.5 完整 PPO 训练循环

```python
class PPOAgent:
    def __init__(self, state_dim=4, action_dim=2, lr=3e-4,
                 clip_eps=0.2, gamma=0.99, lam=0.95,
                 update_epochs=10, batch_size=64):
        self.actor_critic = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.gamma = gamma
        self.lam = lam
        self.update_epochs = update_epochs
        self.batch_size = batch_size

    def collect_trajectory(self, env, num_steps=2048):
        """用旧策略收集数据"""
        states, actions, rewards, log_probs, values, dones = [], [], [], [], [], []
        state = env.reset()
        for _ in range(num_steps):
            state_t = torch.FloatTensor(state)
            with torch.no_grad():
                probs, value = self.actor_critic(state_t)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            next_state, reward, done, _ = env.step(action.item())

            states.append(state)
            actions.append(action.item())
            rewards.append(reward)
            log_probs.append(dist.log_prob(action).item())
            values.append(value.item())
            dones.append(done)
            state = next_state if not done else env.reset()
        return states, actions, rewards, log_probs, values, dones

    def update(self, states, actions, rewards, log_probs_old, values, dones):
        """PPO 多轮更新"""
        # 1. 计算 GAE 优势和回报
        next_value = 0
        advantages = compute_gae(rewards, values, next_value, self.gamma, self.lam)
        advantages = torch.tensor(advantages)
        returns = advantages + torch.tensor(values)

        # 归一化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        log_probs_old = torch.tensor(log_probs_old)

        # 2. 多轮 mini-batch 更新
        n = len(states)
        for epoch in range(self.update_epochs):
            indices = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                idx = indices[start:end]

                # 前向计算新策略
                probs, value = self.actor_critic(states[idx])
                dist = torch.distributions.Categorical(probs)
                log_probs_new = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                # 概率比率
                ratio = torch.exp(log_probs_new - log_probs_old[idx])

                # 裁剪目标
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()

                # Critic 损失
                critic_loss = F.mse_loss(value.squeeze(-1), returns[idx])

                # 总损失（加熵正则鼓励探索）
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), 0.5)
                self.optimizer.step()

    def train(self, env, num_iterations=500):
        for it in range(num_iterations):
            traj = self.collect_trajectory(env)
            self.update(*traj)
```

---

## 第 5 步：PPO 参数汇总

### 网络参数

| 组件 | 参数 | 形状 | 参数量 |
|------|------|------|--------|
| **共享特征层** | $W_1$ | $[4, 128]$ | 512 |
| | $b_1$ | $[128]$ | 128 |
| | $W_2$ | $[128, 128]$ | 16,384 |
| | $b_2$ | $[128]$ | 128 |
| **Actor 头** | $W_a$ | $[128, 2]$ | 256 |
| | $b_a$ | $[2]$ | 2 |
| **Critic 头** | $W_c$ | $[128, 1]$ | 128 |
| | $b_c$ | $[1]$ | 1 |
| **合计** | | | **17,539** |

### 超参数推荐

| 超参数 | 推荐值 | 说明 |
|--------|--------|------|
| 学习率 | $3 \times 10^{-4}$ | Actor 和 Critic 用同一学习率 |
| clip $\epsilon$ | 0.2 | 裁剪范围 |
| $\gamma$ | 0.99 | 折扣因子 |
| GAE $\lambda$ | 0.95 | 优势估计平衡 |
| 更新轮数 | 10 | 每批数据复用次数 |
| mini-batch | 64 | 每次更新的样本数 |
| 熵系数 | 0.01 | 鼓励探索 |
| 梯度裁剪 | 0.5 | 防止梯度爆炸 |
| 轨迹长度 | 2048 | 每次收集的步数 |

---

## PPO 的应用场景

| 应用 | 动作类型 | 典型设置 |
|------|----------|----------|
| Atari 游戏 | 离散 | CNN 特征提取 + MLP 策略头 |
| 机器人运动 | 连续 | 高斯策略（输出均值+方差） |
| 机械臂操作 | 连续 | 高斯策略 + 力/力矩控制 |
| 大模型 RLHF | 离散（token） | Transformer 策略网络 |
| 自动驾驶 | 混合 | 分层策略（高层离散 + 低层连续） |

> [!note] 连续动作的 PPO
> 对于连续动作（如关节角度），策略网络输出高斯分布的均值 $\mu$ 和标准差 $\sigma$：
>
> $$\mu = f_\theta(s), \quad \sigma = e^{g_\theta(s)}$$
> $$a \sim \mathcal{N}(\mu, \sigma^2)$$
>
> 离散用 `Categorical` 分布，连续用 `Normal` 分布，其余 PPO 机制完全一样。

---

## 算法演进路线

```mermaid
flowchart LR
    RL["策略梯度<br/>REINFORCE"] -->|"+ Critic"| AC["Actor-Critic"]
    AC -->|"+ 信任区域"| TRPO["TRPO"]
    TRPO -->|"+ 裁剪替代"| PPO["PPO<br/>主流标准"]
    PPO -->|"+ LLM 应用"| RLHF["RLHF"]
    PPO -->|"+ 组内相对优势"| GRPO["GRPO<br/>DeepSeek"]

    style PPO fill:#e8f5e9
    style RLHF fill:#fce4ec
    style GRPO fill:#f3e5f5
```

| 演进 | 解决了什么 | 代价 |
|------|-----------|------|
| REINFORCE → AC | 降低方差（引入基线） | 多训练一个 Critic |
| AC → TRPO | 保证单调改进（信任区域） | 需要二阶优化，计算昂贵 |
| TRPO → PPO | 简化为一阶裁剪 | 微小性能折衷 |
| PPO → GRPO | 去掉 Critic（组内相对排名） | 需要多次采样 |

---

## 下一步学习

- [[策略梯度与PPO完整流程详解]] — 机器狗 3.0 连续控制版完整流程：REINFORCE 手工验算、GAE、PPO 裁剪逐格验算，本文的展开版
- [[强化学习基础-MDP与贝尔曼方程]] — 策略梯度的数学基础
- [[Q-Learning与DQN完整流程详解]] — 价值型 RL 的对比
- [[DQN完整流程详解]] — 第 2 季：价值路线在连续状态下的完整流程，与本文第 7 节全景对比
- [[RLHF与大模型对齐]] — PPO 如何用于训练 ChatGPT
- [[强化学习在机器人中的应用]] — PPO 在机器人运动控制中的实际部署
- [[Transformer完整流程详解]] — RLHF 中的策略网络就是 Transformer
- [[反向传播详解]] — PPO 的 Actor 和 Critic 都靠反向传播更新
