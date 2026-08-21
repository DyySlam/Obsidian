---
title: Docker 与环境复现
aliases: [Docker与环境复现]
tags: [AI学习, MLOps, Docker, 可复现]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/10-AI工程化与MLOps完整流程|AI 工程化与 MLOps 完整流程]]。

# Docker 与环境复现

容器固定用户空间环境，但不自动固定宿主 GPU 驱动、硬件和外部服务。

## 1. 镜像原则

- 基础镜像使用明确 digest/tag；
- 依赖锁版本和 hash；
- 多阶段构建减少运行镜像；
- 不把密钥写进 Dockerfile/层；
- 使用非 root 用户；
- 设置只读文件系统和最小权限；
- 模型通过受控 artifact 仓库挂载/下载；
- 做漏洞扫描和 SBOM。

## 2. 可复现清单

```text
OS/base image
Python + package lock
CUDA/runtime + driver compatibility
model/data artifact hash
entrypoint + config
locale/timezone
CPU/GPU/内存要求
```

## 3. 缓存

先复制依赖清单安装，再复制源码，可充分利用层缓存。模型权重若频繁更新，不宜烘焙进巨大镜像；但外部下载也要考虑冷启动和供应链校验。

## 4. 健康检查

- liveness：进程活着；
- readiness：模型加载完成、可接流量；
- startup：允许大模型较长初始化。

不要用一次昂贵完整生成作为高频 liveness。

## 5. 验证

在全新机器/CI 中构建镜像、运行 smoke test、检查 API schema 与固定样例，再发布镜像 digest。

下一步：[[AI-机器学习从0到1/10-AI工程化与MLOps/10-GPU推理批处理与扩缩容|GPU推理批处理与扩缩容]]。
