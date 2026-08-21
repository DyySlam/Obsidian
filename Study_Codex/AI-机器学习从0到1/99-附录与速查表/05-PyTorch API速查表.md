---
title: PyTorch API 速查表
aliases: [PyTorch API速查表]
tags: [AI学习, 附录, PyTorch, API, 速查]
status: reference
created: 2026-08-12
---

# PyTorch API 速查表

## Tensor

```python
torch.tensor(data, dtype=torch.float32)
torch.zeros(B, D, device=device)
x.shape; x.dtype; x.device
x.view(B, -1); x.reshape(B, -1)
x.permute(0, 2, 3, 1); x.transpose(-2, -1)
torch.cat(xs, dim=0); torch.stack(xs, dim=0)
x.to(device, non_blocking=True)
```

## 模型与训练

```python
model = nn.Sequential(
    nn.Linear(D, H), nn.ReLU(), nn.Linear(H, C)
)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

model.train()
optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = F.cross_entropy(logits, y)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

## 推理

```python
model.eval()
with torch.inference_mode():
    pred = model(x).argmax(dim=-1)
```

eval() 改变 dropout/BN 行为；inference_mode() 关闭 autograd，二者作用不同，通常一起用。

## 保存

```python
torch.save({"model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step}, path)
ckpt = torch.load(path, map_location="cpu")
model.load_state_dict(ckpt["model"])
```

仅加载可信 artifact，并优先使用安全张量格式/模式。

## DataLoader

```python
loader = DataLoader(ds, batch_size=64, shuffle=True,
                    num_workers=4, pin_memory=True)
```

## 排错

- loss 前打印 logits/labels shape；
- 检查参数 requires_grad 与 grad；
- NaN 时定位首个非有限张量；
- OOM 先减 batch/长度，再 profiler；
- transpose 后 view 前 contiguous；
- device/dtype 必须一致。

官方入口：[PyTorch 文档](https://docs.pytorch.org/docs/stable/)。
