---
title: CNN 训练、推理与模型导出
aliases: [CNN训练推理与模型导出]
tags: [ai课程/cnn, ai课程/工程化]
status: reference
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/05-CNN完整流程|CNN 完整流程]]。

# CNN 训练、推理与模型导出

## 训练

```text
decode image
→ random train transforms
→ batch [B,C,H,W]
→ model logits [B,C_classes]
→ CE []
→ AMP backward/update
→ validate deterministic transforms
→ save best
```

监控每类 recall、混淆矩阵、增强后样本、错误图库、吞吐与显存。

## 推理函数

```python
@torch.inference_mode()
def predict(image,model,transform,class_names,device):
    model.eval()
    x=transform(image).unsqueeze(0).to(device)  # [1,C,H,W]
    logits=model(x)                            # [1,K]
    probs=logits.softmax(-1)[0]                # [K]
    index=int(probs.argmax())
    return class_names[index],float(probs[index])
```

保存并加载 class_names 与 transform 配置。

## 导出前

- 冻结权重和输入 Schema。
- `eval()`。
- 选择代表性动态 batch/尺寸约束。
- 比较 eager 与导出模型数值。
- 测量目标硬件延迟、内存和冷启动。

## 格式

- `state_dict`：Python/PyTorch 重建模型。
- `torch.export`/ONNX：跨运行时图表示，算子支持需验证。
- TorchScript 属于历史路径；新项目按当前官方推荐选型。

导出成功不等于部署正确：预处理、颜色、layout、dtype、后处理和类别顺序同样属于模型契约。

## 批处理

动态 batching 提高吞吐但增加排队延迟；不同尺寸可按桶分组，避免大量 padding。

下一课：[[AI-机器学习从0到1/05-CNN与计算机视觉/13-项目-自定义图像分类器|项目-自定义图像分类器]]
