---
title: LoRA、QLoRA 与全量微调
aliases: [LoRA QLoRA与全量微调]
tags: [AI学习, LLM, LoRA, QLoRA, 微调]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]。

# LoRA、QLoRA 与全量微调

## 1. LoRA 数学与 Shape

冻结原权重 $W_0\in\mathbb{R}^{d_{out}\times d_{in}}$，学习低秩更新：

$$W=W_0+\frac{\alpha}{r}BA$$

其中：

$$A\in\mathbb{R}^{r\times d_{in}},\quad
B\in\mathbb{R}^{d_{out}\times r}$$

若 $W_0=[4096,4096],r=16$：

- 全量权重：$16,777,216$ 参数；
- LoRA：$16(4096+4096)=131,072$ 参数，约 0.78%。

前向：

$$x[B,T,4096]\to xA^\top[B,T,16]\to xA^\top B^\top[B,T,4096]$$

## 2. QLoRA

QLoRA 用低比特形式存储冻结基座权重，在其上训练 LoRA adapter；优化器状态只对应 adapter。它降低显存，不等同于低比特训练全部参数。

## 3. 选择

| 方法 | 显存 | 可训练参数 | 适合 |
|---|---:|---:|---|
| 全量微调 | 最高 | 全部 | 大数据、深度域适配 |
| LoRA | 中低 | adapter | 多任务、快速迭代 |
| QLoRA | 更低 | adapter，基座量化 | 单机/有限显存 |

目标模块常选 q/k/v/o 与 MLP 投影。rank、alpha、dropout 和目标模块必须成为实验变量，而不是照搬默认值。

## 4. 合并与部署

LoRA 可在高精度基座上合并：

$$W_{\text{merged}}=W_0+\frac{\alpha}{r}BA$$

量化基座上的 adapter 合并要遵循框架支持流程，避免在量化整数上直接相加。也可保持 adapter 分离，按请求加载，但服务需要管理版本和兼容性。

可参考 [Transformers PEFT 官方文档](https://huggingface.co/docs/transformers/peft)。下一步：[[AI-机器学习从0到1/08-大语言模型训练与应用/14-量化剪枝与知识蒸馏|量化剪枝与知识蒸馏]]。
