---
title: DQN、经验回放与目标网络
aliases: [DQN经验回放与目标网络]
tags: [ai课程/强化学习, ai课程/深度强化学习]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/06-强化学习完整流程|强化学习完整流程]]。

# DQN、经验回放与目标网络

## 网络

离散动作 DQN：

```text
states [B,D]
Q network → all_q [B,A]
actions [B]
gather → q_selected [B]
```

Target：

$$
y=r+\gamma(1-terminated)\max_{a'}Q_{target}(s',a')
$$

Loss 常用 Huber：$L=Huber(Q_{online}(s,a),y)$，target 必须 detach/no_grad。

## Replay Buffer

存 `(s,a,r,s',terminated,truncated)`，随机采 batch，打破时间相关并重复使用经验。

```text
states [capacity,D]
actions/rewards/dones [capacity]
sample batch [B,...]
```

Buffer 太旧会与当前策略分布差异大；太小相关性高。图像状态可用 uint8/帧堆叠减少内存。

## Target Network

延迟复制 online 参数：

```python
target.load_state_dict(online.state_dict())  # hard update
```

或 Polyak：$\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$。它让 bootstrap target 变化更慢。

## Double DQN

online 选动作，target 估值：

$$
a^*=argmax_aQ_{online}(s',a),\quad y=r+\gamma Q_{target}(s',a^*)
$$

降低 max 过估计。

## 训练/使用

先随机收集 warmup；每环境步添加 transition，按频率更新网络与 target。评估使用独立环境和固定 seeds，不带训练探索。

## 失败点

- terminal mask 错。
- target 未 detach。
- gather 轴错。
- reward 尺度异常。
- buffer 存了会被后续修改的引用。
- 评估仍用 epsilon。

下一课：[[AI-机器学习从0到1/06-强化学习/10-Policy Gradient与REINFORCE|Policy Gradient与REINFORCE]]
