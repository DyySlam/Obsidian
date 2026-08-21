---
title: Diffusion 正向加噪与反向去噪
aliases: [Diffusion正向加噪与反向去噪]
tags: [AI学习, 生成模型, Diffusion, 去噪]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# Diffusion 正向加噪与反向去噪

## 1. 正向过程

逐步加高斯噪声：

$$q(x_t|x_{t-1})=\mathcal N(\sqrt{1-\beta_t}x_{t-1},\beta_tI)$$

令 $\alpha_t=1-\beta_t,\bar\alpha_t=\prod_{s=1}^t\alpha_s$，可一步采样：

$$x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,\quad\epsilon\sim\mathcal N(0,I)$$

## 2. 训练

随机采样干净图 $x_0$、时间步 $t$ 与噪声 $\epsilon$，构造 $x_t$，让网络预测噪声：

$$\mathcal L=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t,c)\|_2^2$$

Shape：

| 张量 | Shape |
|---|---|
| $x_0,x_t,\epsilon$ | $[B,C,H,W]$ |
| timestep $t$ | $[B]$ |
| time embedding | $[B,d_t]$ |
| 文本条件 $c$ | $[B,S,d_c]$ |
| 预测噪声 | $[B,C,H,W]$ |

也可预测 $x_0$ 或 velocity $v$，必须与 scheduler 定义匹配。

## 3. 推理

从 $x_T\sim\mathcal N(0,I)$ 开始，按 scheduler 重复：

$$x_t\xrightarrow{\epsilon_\theta}x_{t-1}$$

直到 $x_0$。训练只抽一个随机 t 就能学习所有噪声级别，推理却需多步，因而采样速度是核心问题。

## 4. Classifier-Free Guidance

同一网络学习有条件和无条件预测：

$$\hat\epsilon=\epsilon_{\text{uncond}}+
w(\epsilon_{\text{cond}}-\epsilon_{\text{uncond}})$$

$w$ 增大通常增强条件遵循，但过大可能过饱和、降低多样性。

下一步：[[AI-机器学习从0到1/09-生成模型与多模态/05-UNet与Diffusion Transformer|UNet与Diffusion Transformer]]。
