---
title: 项目：小型 Diffusion 或图文检索系统
aliases: [项目-小型Diffusion或图文检索系统]
tags: [AI学习, 生成模型, 多模态, 项目]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/09-生成模型与多模态完整流程|生成模型与多模态完整流程]]。

# 项目：小型 Diffusion 或图文检索系统

二选一完成；算力有限时推荐 B。

## A. 小型 Diffusion

数据：MNIST/CIFAR-10 或许可清晰的小图集合。

路线：

1. 规范化到固定范围；
2. 定义 beta/noise schedule；
3. 随机 t 构造 $x_t$；
4. 小型 UNet 预测噪声；
5. MSE 训练并使用 EMA；
6. 固定 seed 周期采样；
7. 比较采样步数与 scheduler；
8. 保存模型、配置和采样网格。

验收：能在一个小 batch 过拟合；$x_t$ 噪声随 t 增强；输出 shape 与输入一致；训练/采样 prediction type 一致。

## B. 图文检索

数据：授权图片与描述。

路线：

1. 按原始媒体划分 train/val/test；
2. 图像增强与文本 tokenize；
3. 双 Encoder 输出 $[B,d]$；
4. 构造 $[B,B]$ 相似度矩阵；
5. 双向对比损失训练；
6. 预计算图库 embedding；
7. 文搜图/图搜文 API；
8. Recall@1/5/10 与失败案例。

## 通用实验表

| run | 数据版本 | 模型 | 关键参数 | val 指标 | 显存/耗时 |
|---|---|---|---|---:|---|
| baseline |  |  |  |  |  |
| ablation-1 |  |  |  |  |  |

## 最终交付

- [ ] 可复现环境与命令
- [ ] 数据卡与许可
- [ ] shape 单元测试
- [ ] checkpoint 与恢复
- [ ] 固定评测脚本
- [ ] 结果可视化和失败样例
- [ ] 推理 demo
- [ ] 限制与下一步

工程化继续见 [[AI-机器学习从0到1/10-AI工程化与MLOps/README|10-AI工程化与MLOps-模块导航]]。
