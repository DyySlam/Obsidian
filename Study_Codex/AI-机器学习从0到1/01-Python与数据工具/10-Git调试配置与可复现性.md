---
title: Git、调试、配置与可复现性
aliases:
  - 10-Git调试配置与可复现性
tags:
  - ai课程/python
  - ai课程/工程化
  - ai课程/第4周
status: reference
created: 2026-08-12
verified_on: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、实例与数据处理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# Git、调试、配置与可复现性

## 学习目标

- 理解工作区、暂存区和提交历史。
- 使用 Git 检查、比较和记录代码变化。
- 建立可复现的项目目录、环境和配置。
- 使用日志、断言和最小复现定位问题。
- 理解随机种子能保证什么、不能保证什么。
- 为每次机器学习实验保存足够的上下文。

前置：[[09-数据可视化]]  
关联：[[AI-机器学习从0到1/10-AI工程化与MLOps/01-机器学习标准项目结构|机器学习标准项目结构]]、[[AI-机器学习从0到1/10-AI工程化与MLOps/02-配置日志与随机种子|配置日志与随机种子]]、[[AI-机器学习从0到1/10-AI工程化与MLOps/04-实验跟踪与消融实验|实验跟踪与消融实验]]  
模块导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

## 1. 为什么机器学习尤其需要可复现性

同一份模型代码可能因为以下变化得到不同结果：

- 输入数据或划分发生变化。
- 预处理顺序或统计量变化。
- 包版本、硬件或底层算法变化。
- 随机初始化和 batch 顺序变化。
- 超参数变化但没有被记录。
- 训练中断后加载了错误 Checkpoint。

可复现性不是“我记得当时怎么做”，而是让未来的自己或他人能回答：

```text
哪个代码版本
+ 哪份数据
+ 哪个环境
+ 哪组配置
+ 哪个随机状态
+ 哪条运行命令
= 这个实验结果
```

## 2. Git 的三个主要区域

```mermaid
flowchart LR
    WD["工作区<br/>正在编辑"] -->|git add| INDEX["暂存区<br/>准备提交"]
    INDEX -->|git commit| REPO["本地仓库历史"]
    REPO -->|git push| REMOTE["远程仓库"]
```

- 工作区：当前磁盘上的文件。
- 暂存区：下一次提交准备包含的快照。
- 提交：带有作者、时间和说明的历史节点。
- 远程仓库：用于协作和备份的共享仓库。

## 3. 初始化与身份配置

在一个新项目目录中：

```bash
git init
git status
```

首次使用 Git 时可能需要配置身份：

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

`--global` 会影响当前用户的所有仓库；团队或身份不同的项目可以去掉它，在仓库级单独配置。

> [!warning]
> `git init`、`git add` 和 `git commit` 都会改变项目状态。学习命令时应在专门的练习目录操作，不要对不熟悉的现有仓库批量暂存或提交。

## 4. 日常最小工作流

```bash
git status --short
git diff
git add path/to/file.py
git diff --staged
git commit -m "Add data validation"
git log --oneline --decorate -n 10
```

顺序含义：

1. `status`：有哪些未跟踪、已修改或已暂存文件。
2. `diff`：工作区相对暂存区改了什么。
3. `add`：选择要进入下一次提交的内容。
4. `diff --staged`：提交前复核暂存内容。
5. `commit`：记录一个有意义的快照。
6. `log`：查看历史。

[Git `status` 官方文档](https://git-scm.com/docs/git-status)说明，状态会区分相对 HEAD、暂存区和工作区的差异；[Git `diff` 官方文档](https://git-scm.com/docs/git-diff)解释了未暂存与已暂存差异的比较方式。

### `git status --short` 常见标记

```text
?? file.py    未跟踪
 M file.py    工作区已修改，未暂存
M  file.py    修改已暂存
A  file.py    新文件已暂存
```

前一列表示暂存区状态，后一列表示工作区状态。

## 5. 小而完整的提交

好的提交应：

- 只做一个逻辑变化。
- 代码、测试和必要文档一起提交。
- 提交前能运行相关检查。
- 提交信息说明“做了什么”，必要时解释“为什么”。

示例：

```text
Add validation for missing target values
Fix train/validation leakage in scaler fitting
Document dataset column meanings
```

不要把缓存、模型权重、原始隐私数据和几百个无关改动混成一次提交。

## 6. `.gitignore`

机器学习项目常见忽略项：

```gitignore
# Python
__pycache__/
*.py[cod]
.venv/

# Notebook
.ipynb_checkpoints/

# Local configuration and secrets
.env
*.key

# Generated outputs
reports/figures/
checkpoints/
artifacts/

# Large or private local data
data/raw/
data/interim/
```

是否忽略 `data/processed/` 取决于数据大小、许可和团队的数据版本方案。

> [!danger] `.gitignore` 不是安全边界
> 它只能减少误添加。已经提交的密钥仍存在历史中；一旦泄露，应立即撤销/轮换密钥，而不是只删除文件。

通常应版本化：

- 代码和测试。
- 小型公开示例数据或数据生成脚本。
- 依赖声明。
- 配置模板，不含秘密。
- 数据说明、实验说明和复现命令。

## 7. 推荐项目结构

```text
ml-project/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   └── baseline.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
├── src/
│   ├── data.py
│   ├── features.py
│   ├── train.py
│   └── evaluate.py
├── tests/
├── reports/
│   └── figures/
└── checkpoints/
```

原则：

- 原始数据只读。
- 中间和处理数据可由代码重建。
- Notebook 用于探索，稳定逻辑迁入 `src/`。
- 配置与代码分离。
- 训练产物与源码分离。

## 8. 记录环境

检查解释器和包：

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip list
python -m pip freeze > requirements-lock.txt
```

`pip freeze` 可以记录当前环境，但可能包含未真正需要的间接或实验包。长期项目更适合：

- 在 `pyproject.toml` 声明直接依赖与允许版本范围。
- 通过 lockfile 或环境导出记录一次可安装的精确解析。
- 在实验元数据中保存真正运行时的包版本。

重要信息：

```python
import platform
import sys
import numpy as np

environment = {
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
}
print(environment)
```

GPU 项目还应记录 CUDA、驱动、PyTorch 和 GPU 型号。

## 9. 配置与代码分离

不要把所有实验参数散落在代码里：

```python
from dataclasses import asdict, dataclass
import json


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    learning_rate: float = 0.001
    batch_size: int = 32
    num_epochs: int = 20
    hidden_size: int = 128


config = TrainConfig()

with open("run_config.json", "w", encoding="utf-8") as file:
    json.dump(asdict(config), file, ensure_ascii=False, indent=2)
```

这里 `frozen=True` 防止运行中意外修改配置对象。真正的实验仍应把最终解析后的配置保存到输出目录，因为默认值、命令行覆盖和配置文件可能共同决定结果。

## 10. 随机种子

### Python 与 NumPy

```python
import random
import numpy as np

seed = 42
random.seed(seed)
rng = np.random.default_rng(seed)
```

推荐将 NumPy `Generator` 显式传给需要随机性的函数：

```python
def shuffled_indices(size, rng):
    return rng.permutation(size)
```

这比到处依赖隐式全局随机状态更容易测试和组合。NumPy 官方建议通过 `default_rng` 创建 `Generator`。[NumPy Random 官方文档](https://numpy.org/doc/stable/reference/random/)

### PyTorch 预览

```python
import torch

torch.manual_seed(seed)
```

更严格的确定性可能需要：

```python
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
```

但确定性操作可能更慢，某些算子没有确定性实现。PyTorch 官方明确指出：跨版本、跨平台以及 CPU/GPU 之间不保证完全相同，即使使用相同种子。[PyTorch Reproducibility 官方说明](https://docs.pytorch.org/docs/stable/notes/randomness)

### 随机种子不能替代多次实验

如果模型对 seed 很敏感，只报告最好 seed 会产生选择偏差。应运行多个 seed 并报告均值、标准差或置信区间：

```text
score = 0.812 ± 0.009 over 5 seeds
```

## 11. 实验输出目录

每次运行使用唯一目录：

```text
runs/2026-08-12_143500_baseline/
├── config.json
├── environment.json
├── metrics.jsonl
├── stdout.log
├── training_curve.png
└── checkpoint_best.pt
```

建议记录：

- 运行 ID 和时间。
- Git commit hash 以及工作区是否干净。
- 数据版本或校验和。
- 完整配置与随机种子。
- 环境和设备。
- 每轮指标与最佳 Checkpoint。
- 失败状态和错误堆栈。

获取当前 Git 提交：

```bash
git rev-parse HEAD
git status --porcelain
```

工作区非空时，即便 commit hash 相同，也可能运行了未提交代码，因此两项都要记录。

## 12. 日志而不是到处 `print`

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

logger.info("Loading data")
logger.info("X shape=%s, y shape=%s", (100, 20), (100,))
```

日志级别：

| 级别 | 用途 |
|---|---|
| `DEBUG` | 详细中间状态、Shape |
| `INFO` | 正常阶段和主要指标 |
| `WARNING` | 可继续但值得注意的问题 |
| `ERROR` | 当前操作失败 |
| `CRITICAL` | 系统级严重失败 |

不要把 Token、密钥、个人隐私数据或整批原始样本写进日志。

## 13. 系统化调试

遇到错误时使用以下顺序：

```mermaid
flowchart TD
    REPRO["稳定复现"] --> MIN["缩小到最小例子"] --> OBS["观察类型/Shape/范围"]
    OBS --> HYP["提出单个假设"] --> TEST["设计检查"] --> FIX["最小修复"]
    FIX --> REG["增加回归测试"]
```

### 第一步：阅读完整错误

从 Traceback 最后一行了解异常类型，再向上找到自己代码最先出现的位置。

### 第二步：打印结构而不是整个大数组

```python
print("type:", type(X))
print("shape:", X.shape)
print("dtype:", X.dtype)
print("finite:", np.isfinite(X).all())
print("min/max:", np.nanmin(X), np.nanmax(X))
```

### 第三步：验证不变量

```python
def validate_training_arrays(X, y):
    if X.ndim != 2:
        raise ValueError(f"X 应为 [N,D]，实际 {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y 应为 [N]，实际 {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X 与 y 样本数不一致")
    if not np.isfinite(X).all():
        raise ValueError("X 含 NaN 或 Inf")
```

### 第四步：在极小数据上运行

先使用 8 个样本、1 个 batch、2 个 epoch。确认流程正确后再扩大规模。

### 第五步：一次只改变一个变量

同时更换模型、数据增强、优化器和学习率后，无法判断结果变化来自哪里。

## 14. 常见机器学习故障信号

| 现象 | 首批检查 |
|---|---|
| Loss 为 NaN | 输入有限性、学习率、除零、log(0)、梯度爆炸 |
| Shape mismatch | 每层输入输出、batch 维、类别维 |
| 训练准确率不变 | 标签、Loss、参数是否更新、学习率 |
| 验证异常优秀 | 数据泄漏、重复用户、标签泄漏 |
| 每次运行差异极大 | seed、划分、小数据量、不稳定训练 |
| GPU 内存不足 | batch、序列长度、分辨率、梯度/优化器状态 |
| 推理结果与训练评估不同 | 预处理、train/eval 模式、权重版本 |

后续会在 [[AI-机器学习从0到1/04-深度学习基础/15-深度学习训练故障诊断|深度学习训练故障诊断]] 建立更完整的排查树。

## 15. Notebook 的可复现陷阱

Notebook 可以不按从上到下的顺序执行，因此内存状态可能与文档顺序不一致。

提交或交付前：

1. 重启 Kernel。
2. 从头运行全部单元格。
3. 确认没有依赖隐藏变量。
4. 将稳定逻辑迁到模块函数。
5. 删除不必要的大输出和秘密信息。

> [!warning]
> “我的 Notebook 现在能运行”不等于“空环境从头能运行”。真正验收是清空状态后按文档顺序复现。

## 16. 一个最小实验元数据例子

```python
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import platform
import sys
import numpy as np


@dataclass(frozen=True)
class Config:
    seed: int = 42
    learning_rate: float = 0.001
    batch_size: int = 32


def build_metadata(config):
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }


metadata = build_metadata(Config())
print(json.dumps(metadata, ensure_ascii=False, indent=2))
```

真实项目再加入 Git、数据版本、设备和运行结果。

## 17. 常见错误

> [!bug] 只保存最终模型
> 没有配置、代码版本、Tokenizer 和预处理器时，权重可能无法正确使用。

> [!bug] 固定 seed 后只跑一次
> 复现一个随机结果不等于结果稳健。正式比较应使用多个 seed。

> [!bug] 把大数据和 Checkpoint 直接提交 Git
> 普通 Git 不适合大型二进制频繁变化。使用数据/模型仓库、对象存储、DVC 或 Git LFS 等合适方案。

> [!bug] 日志只有“出错了”
> 记录阶段、输入 Shape、关键配置和原始异常链，才能定位问题。

> [!bug] 调试时一次改很多项
> 无法验证假设，也难以回滚。保持最小变化并记录结果。

## 18. 练习

### 练习 1：提交计划

你同时修改了数据清洗、训练模型、README，并生成了 2 GB Checkpoint。设计合理的提交拆分和忽略方案。

### 练习 2：复现实验

列出复现一次训练至少需要记录的 10 项信息。

### 练习 3：调试 Shape

输入 `X [64,20]`，权重 `W [30,10]`，执行 `X @ W` 报错。指出问题、两种可能修复及各自含义。

> [!question]- 答案
> 内部维 `20` 与 `30` 不匹配。若输入本应有 30 个特征，应修正数据/预处理为 `[64,30]`；若模型本应接收 20 个特征，应把权重改为 `[20,10]`。不能只为消除报错随意 reshape。

## 19. 完成检查

- [ ] 能解释工作区、暂存区和提交。
- [ ] 能在提交前使用 `status`、`diff` 和 `diff --staged` 检查变化。
- [ ] 能设计合理的项目目录和 `.gitignore`。
- [ ] 能记录环境、配置、Git 与数据版本。
- [ ] 能解释 seed 的能力边界。
- [ ] 能按最小复现—假设—检查—回归测试流程调试。
- [ ] 已完成三个练习。

## 下一课

[[11-项目-CSV到数据分析报告]]
