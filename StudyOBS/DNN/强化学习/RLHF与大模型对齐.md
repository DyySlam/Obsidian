---
tags:
  - 深度学习
  - 强化学习
  - RLHF
  - DPO
  - GRPO
  - LLM
  - 大模型
created: 2026-08-14
aliases:
  - 人类反馈强化学习
  - 大模型对齐
  - Direct Preference Optimization
  - Group Relative Policy Optimization
---

# RLHF 与大模型对齐

> [!abstract] 概述
> 预训练的大语言模型（如 GPT、LLaMA）会"胡说八道"——它只学会了"下一个词该接什么"，但不知道"什么该说、什么不该说"。RLHF（Reinforcement Learning from Human Feedback）就是用人类反馈来"教会模型什么是对的"。
>
> ChatGPT 的成功不只靠预训练，RLHF 是关键的一步。本文从三步流程讲到 DPO、GRPO 等最新替代方案，连接 [[策略梯度与PPO详解]] 和 [[Transformer完整流程详解]] 的知识。

---

## 为什么要对齐？

### 预训练模型的问题

| 问题 | 例子 |
|------|------|
| **不遵循指令** | 你问"翻译这句话"，它继续补全而非翻译 |
| **有害内容** | 你问"怎么做危险的事"，它真的回答了 |
| **幻觉** | 编造不存在的引用、事实 |
| **风格不符** | 过于机械，不像对话 |

> [!example] 类比：一个读万卷书但不懂社交的人
> 预训练模型像一个读了整个图书馆的人——知识渊博，但不知道在什么场合该说什么。你问"今天天气怎样"，他可能开始背诵气象学教科书。RLHF 就是教他"像正常人一样对话"。

---

## RLHF 三步流程

```mermaid
flowchart TD
    PRE["预训练模型<br/>LLaMA / GPT 基座"] --> SFT

    subgraph SFT["第一步：监督微调 (SFT)"]
        S1["人工编写指令-回答对"] --> S2["标准交叉熵训练<br/>学习指令跟随格式"]
    end

    SFT --> RM

    subgraph RM["第二步：训练奖励模型"]
        R1["人工标注偏好对<br/>(y_w ≻ y_l | x)"] --> R2["训练 RM<br/>学习人类偏好"]
    end

    RM --> PPO

    subgraph PPO["第三步：PPO 强化学习"]
        P1["模型生成回答<br/>RM 给奖励"] --> P2["PPO 更新策略<br/>最大化奖励 + KL 约束"]
    end

    PPO --> FINAL["对齐后的模型<br/>ChatGPT / LLaMA-Chat"]

    style PRE fill:#e1f5fe
    style SFT fill:#e8f5e9
    style RM fill:#fff3e0
    style PPO fill:#f3e5f5
    style FINAL fill:#c8e6c9
```

### 第一步：SFT（监督微调）

用人工编写的高质量问答对，让模型学会"按指令回答"：

| 输入 | 期望输出 |
|------|----------|
| "请翻译：我爱猫" | "I love cats" |
| "解释什么是递归" | "递归是指函数调用自身……" |

训练方式就是标准的**交叉熵损失**（和预训练一样，但数据是指令格式）：

$$L_{SFT} = -\sum_t \log p_\theta(y_t | x, y_{<t})$$

> [!note] SFT 的作用
> SFT 教会模型"什么是指令、什么是回答"的格式。但 SFT 只学了一种"正确答案"，而现实中同一个问题可以有多种好的回答——这就是为什么需要第二步。

### 第二步：训练奖励模型（Reward Model）

#### 偏好数据格式

对于同一个输入 $x$，模型生成两个回答 $y_w$（preferred）和 $y_l$（rejected），人工标注哪个更好：

$$y_w \succ y_l \mid x$$

| 输入 $x$ | 好回答 $y_w$ | 差回答 $y_l$ |
|----------|-------------|-------------|
| "怎么写快排？" | 详细代码 + 解释 | "去 Google 搜" |
| "你是谁？" | "我是一个 AI 助手" | "我不知道你是谁" |

#### RM 训练

奖励模型通常用 SFT 模型初始化，输出一个标量奖励值 $r_\phi(x, y)$。

**Bradley-Terry 模型**：好回答的奖励应高于差回答：

$$P(y_w \succ y_l | x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$$

损失函数（最大化偏好对的概率）：

$$L_{RM} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$$

```python
class RewardModel(nn.Module):
    """奖励模型：输入 (prompt, response)，输出标量奖励"""
    def __init__(self, base_model):
        super().__init__()
        self.transformer = base_model  # 通常用 SFT 模型初始化
        self.reward_head = nn.Linear(hidden_dim, 1)  # 输出一个标量

    def forward(self, input_ids):
        # 取最后一个 token 的隐藏状态 → 投影到标量
        hidden = self.transformer(input_ids)  # [batch, seq_len, hidden_dim]
        last_hidden = hidden[:, -1, :]       # [batch, hidden_dim]
        reward = self.reward_head(last_hidden) # [batch, 1]
        return reward

# RM 训练
def train_reward_model(rm, optimizer, preferred, rejected):
    r_w = rm(preferred)  # 好回答的奖励
    r_l = rm(rejected)   # 差回答的奖励
    loss = -torch.log(torch.sigmoid(r_w - r_l)).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 第三步：PPO 强化学习

这一步把 [[策略梯度与PPO详解]] 中的 PPO 应用到 LLM 上：

| RL 概念 | RLHF 中的对应 |
|---------|---------------|
| 状态 $s$ | 输入 prompt $x$ + 已生成的 token |
| 动作 $a$ | 下一个 token |
| 策略 $\pi_\theta$ | LLM 本身（Transformer） |
| 奖励 $r$ | RM 给出的奖励值 |
| 回报 $G_t$ | 整个回答的 RM 奖励 |

**PPO 目标**：

$$\max_\theta \; \mathbb{E}_{x \sim D, y \sim \pi_\theta}\left[ r_\phi(x, y) - \beta \cdot \text{KL}(\pi_\theta(\cdot|x) \| \pi_{ref}(\cdot|x)) \right]$$

| 项 | 含义 |
|-----|------|
| $r_\phi(x, y)$ | 奖励模型给回答的分数 |
| $\beta \cdot \text{KL}$ | KL 惩罚，防止模型偏离参考模型 $\pi_{ref}$ 太远 |
| $\pi_{ref}$ | SFT 模型（冻结不训练），作为"别太偏"的锚 |

> [!important] 为什么需要 KL 惩罚？
> 如果没有 KL 约束，模型会"钻奖励模型的空子"——找到某些回答模式能拿高分但不自然（reward hacking）。KL 惩罚强制模型"不能偏离 SFT 模型太远"，保证回答质量。

#### PPO-RLHF 的特殊之处

与标准 PPO 相比，LLM 的 PPO 有几个特殊设计：

| 特殊设计 | 原因 |
|----------|------|
| **Reference Model** | 额外维护一个冻结的 SFT 模型计算 KL |
| **多 token 序列** | 一个回答由多个 token 组成，奖励只在最后给 |
| **Token-level KL** | 每步的 KL 散度累加 |
| **Adaptive KL** | KL 系数 $\beta$ 自适应调整 |

```python
def ppo_rlhf_step(policy_model, ref_model, reward_model, 
                  prompts, clip_eps=0.2, beta=0.1):
    """单步 PPO-RLHF 训练"""
    # 1. 用当前策略生成回答
    responses = policy_model.generate(prompts)
    
    # 2. 计算奖励（RM 评分）
    with torch.no_grad():
        rewards = reward_model(prompts, responses)  # [batch]
    
    # 3. 计算 KL 惩罚
    log_p_new = policy_model.log_prob(responses, prompts)
    with torch.no_grad():
        log_p_ref = ref_model.log_prob(responses, prompts)
    kl = (log_p_new - log_p_ref).sum(dim=-1).mean()
    
    # 4. 最终奖励 = RM 奖励 - KL 惩罚
    final_rewards = rewards - beta * kl
    
    # 5. 计算 GAE 优势（需要 Value Model）
    # ... 同标准 PPO
    
    # 6. PPO 裁剪目标（同标准 PPO）
    ratio = torch.exp(log_p_new - log_p_old)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    actor_loss = -torch.min(surr1, surr2).mean()
    
    # 7. Value 损失 + KL 惩罚
    loss = actor_loss + 0.5 * critic_loss + beta * kl
    return loss
```

---

## DPO：绕过 RM 和 PPO

### 3.1 DPO 的核心洞察

RLHF 的三步流程（SFT → RM → PPO）复杂且不稳定。DPO（Direct Preference Optimization）发现：**可以跳过 RM 训练和 PPO，直接从偏好数据优化策略**。

### 3.2 DPO 的数学推导

通过 Bradley-Terry 模型和 RLHF 的最优解，可以推导出：

$$r(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)$$

即奖励函数可以**隐式地**用策略和参考模型的 log 比表示。代入偏好损失：

$$L_{DPO} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)$$

### 3.3 DPO vs RLHF 对比

| 维度 | RLHF (PPO) | DPO |
|------|------------|-----|
| RM 训练 | 需要 | 不需要 |
| 在线采样 | 需要（策略生成回答） | 不需要（用离线偏好数据） |
| 训练稳定性 | 不稳定（PPO + RM 联合优化） | 稳定（类似 SFT） |
| 计算成本 | 高（4 个模型：policy, ref, RM, value） | 低（2 个模型：policy, ref） |
| 性能 | 上限高 | 略低于 PPO，但差距小 |
| 适合场景 | 追求极致性能 | 快速迭代、资源有限 |

```python
def dpo_loss(policy_model, ref_model, preferred, rejected, prompts, beta=0.1):
    """DPO 损失"""
    # 策略模型的 log 概率
    log_p_w = policy_model.log_prob(preferred, prompts)
    log_p_l = policy_model.log_prob(rejected, prompts)
    
    # 参考模型的 log 概率（不参与梯度）
    with torch.no_grad():
        log_p_w_ref = ref_model.log_prob(preferred, prompts)
        log_p_l_ref = ref_model.log_prob(rejected, prompts)
    
    # log ratio
    log_ratio_w = log_p_w - log_p_w_ref
    log_ratio_l = log_p_l - log_p_l_ref
    
    # DPO 损失
    loss = -F.logsigmoid(beta * (log_ratio_w - log_ratio_l)).mean()
    return loss
```

> [!tip] DPO 的直觉
> DPO 直接告诉模型："好回答 $y_w$ 的概率要高于参考模型，差回答 $y_l$ 的概率要低于参考模型"。不需要训 RM，不需要采样生成，就像一个特殊的 SFT。

---

## GRPO：DeepSeek 的创新

### 4.1 GRPO 解决什么问题？

PPO 需要训练一个 Value/Critic 网络来估计优势——对 LLM 来说这个 Critic 和策略网络一样大，**显存翻倍**。

GRPO（Group Relative Policy Optimization）的核心创新：**用组内相对排名替代 Critic**。

### 4.2 GRPE 的核心流程

```mermaid
flowchart TD
    Q["输入问题 x"] --> G["当前策略生成 G 个回答<br/>y_1, y_2, ..., y_G"]
    G --> R["计算每个回答的奖励<br/>r_1, r_2, ..., r_G"]
    R --> A["计算组内相对优势<br/>A_i = (r_i - mean) / std"]
    A --> PPO["PPO 裁剪目标更新策略<br/>（不需要 Critic）"]

    style G fill:#e1f5fe
    style R fill:#e8f5e9
    style A fill:#fff3e0
    style PPO fill:#f3e5f5
```

### 4.3 组内相对优势

对同一问题生成 $G$ 个回答（如 $G = 8$），计算奖励后做标准化：

$$A_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G)}$$

| 情况 | $A_i$ 值 | 效果 |
|------|---------|------|
| 回答是组内最好的 | > 0（大） | 增大该回答的概率 |
| 回答是组内最差的 | < 0（大负值） | 减小该回答的概率 |
| 回答是组内中等 | ≈ 0 | 几乎不更新 |

> [!important] GRPO vs PPO 的关键区别
> | 维度 | PPO | GRPO |
> |------|-----|------|
> | 优势估计 | Critic 网络预测 $V(s)$ | 组内奖励标准化 |
> | 需要的模型数 | 4（policy, ref, RM, value） | 2（policy, ref） |
> | 显存 | 高 | 低 |
> | 适合任务 | 通用 | 可验证奖励（数学、代码） |

### 4.4 GRPO 的改进方向

| 改进 | 解决什么问题 | 做法 |
|------|-------------|------|
| **Token-mean** | 长序列平均削弱信号 | 按 token 平均而非按序列平均 |
| **Clip-higher** | 正优势裁剪过紧导致探索不足 | 正负优势用不同裁剪上界 |
| **RLEP** | 忘记之前学好的技能 | 经验回放高质量轨迹 |

---

## 各对齐方法对比总表

| 方法 | 训练 RM | 在线采样 | 需要 Critic | 训练稳定性 | 计算成本 | 代表应用 |
|------|---------|----------|-------------|-----------|----------|----------|
| **RLHF (PPO)** | ✓ | ✓ | ✓ | 不稳定 | 最高 | ChatGPT |
| **DPO** | ✗ | ✗ | ✗ | 稳定 | 低 | LLaMA-2 Chat |
| **GRPO** | ✗ | ✓ | ✗ | 较稳定 | 中 | DeepSeek-R1 |
| **RLAIF** | ✓ (AI 标注) | ✓ | ✓ | 不稳定 | 中 | Constitutional AI |
| **SimPO** | ✗ | ✗ | ✗ | 稳定 | 最低 | 轻量对齐 |

---

## 与之前知识的连接

```mermaid
flowchart TD
    TRANSFORMER["[[Transformer完整流程详解]]<br/>预训练模型 = Transformer"] --> SFT["SFT<br/>标准 CrossEntropy 微调"]
    SFT --> RLHF
    PPO_DOC["[[策略梯度与PPO详解]]<br/>PPO 裁剪机制"] --> RLHF["RLHF<br/>PPO + RM + KL"]
    RLHF --> DPO["DPO<br/>去掉 RM 和 PPO"]
    RLHF --> GRPO["GRPO<br/>去掉 Critic"]
    LOSS["[[任务与函数选型指南]]<br/>CrossEntropy / 偏好损失"] --> SFT
    LOSS --> DPO

    style TRANSFORMER fill:#e1f5fe
    style PPO_DOC fill:#f3e5f5
    style RLHF fill:#fce4ec
    style DPO fill:#e8f5e9
    style GRPO fill:#fff3e0
```

> [!important] 知识串联
> RLHF 把整个知识库串起来了：
> - **Transformer** 是预训练模型和策略网络的基础架构
> - **CrossEntropy** 是 SFT 和预训练的损失函数
> - **PPO** 是 RLHF 的策略优化算法
> - **反向传播** 是所有模型参数更新的机制
> - **优化器**（AdamW）驱动所有梯度下降

---

## 实际维度拆解

以 LLaMA-7B 的 RLHF 为例：

| 模型 | 参数量 | 用途 | 是否训练 |
|------|--------|------|----------|
| Policy Model (LLaMA-7B) | 7B | 策略 $\pi_\theta$ | ✓ 训练 |
| Reference Model (LLaMA-7B) | 7B | SFT 模型冻结 | ✗ 冻结 |
| Reward Model | 7B | RM $r_\phi$ | 先训练后冻结 |
| Value Model | 7B | Critic $V_\phi$ | ✓ 训练 |
| **总计显存** | ~28B | | |

| 步骤 | 输入 | 输出 | 损失函数 |
|------|------|------|----------|
| SFT | prompt + response | token 概率 | CrossEntropy |
| RM 训练 | prompt + 2 responses | 标量奖励差 | $-\log\sigma(r_w - r_l)$ |
| PPO | prompt | 生成 response → RM 评分 | PPO clipped + KL |

> [!warning] RLHF 的显存挑战
> PPO-RLHF 需要 4 个 7B 模型同时驻留显存，约 28B 参数（fp16 约 56GB）。实际训练中常用 LoRA、DeepSpeed ZeRO、Offload 等技术降低显存。DPO 只需 2 个模型，成本减半。

---

## 下一步学习

- [[策略梯度与PPO详解]] — RLHF 中 PPO 的基础原理和代码
- [[Transformer完整流程详解]] — RLHF 的策略网络就是 Transformer
- [[强化学习基础-MDP与贝尔曼方程]] — RL 的数学基础
- [[大模型完整生命周期-从训练到使用]] — RLHF 在大模型生命周期中的位置
- [[任务与函数选型指南]] — SFT 用 CrossEntropy，DPO 用偏好损失
- [[强化学习在机器人中的应用]] — RLHF 思想如何迁移到 VLA 模型
- [[Jev决策模型完整流程详解]] — RLCD：RLHF 发明人做的亲兄弟——奖励从"人类偏好"换成"真实结果"，专校准概率
