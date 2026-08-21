---
title: AI工程化与MLOps完整流程
aliases: [MLOps完整流程, 模型从实验到生产]
tags: [ai课程, mlops, 部署, 监控, 测试, 可复现]
status: active
created: 2026-08-12
---

# AI 工程化与 MLOps 完整流程

> [!abstract] 本章目标
> 以“客户流失预测 API”为贯穿案例，把 Notebook 中的一次成功实验变成 **可复现、可测试、可部署、可监控、可回滚** 的生产系统。模型只是其中一个制品；真正要管理的是数据、代码、配置、模型、环境和线上行为之间的完整血缘。

前置：

- [[AI-机器学习从0到1/00-完整主讲义/03-经典机器学习完整流程|经典机器学习完整流程]]
- [[AI-机器学习从0到1/00-完整主讲义/08-大语言模型完整生命周期|大语言模型完整生命周期]]

---

## 1. 从 Notebook 到系统，中间缺了什么

Notebook 中常见流程：

```text
读取 CSV → 清洗 → 训练 → 打印 accuracy → 保存模型
```

生产系统还必须回答：

- 这个模型用哪一版数据训练？
- 特征代码在线上是否完全一致？
- 为什么本周预测分布变了？
- 新模型是否通过业务与安全门槛？
- 部署失败怎样在几分钟内回滚？
- 用户请求如何追踪到模型版本？
- 数据或模型出了问题由谁负责？

```mermaid
flowchart LR
    PROB["业务问题与指标"] --> DATA["数据契约与版本"]
    DATA --> FEAT["特征流水线"]
    FEAT --> TRAIN["训练与实验追踪"]
    TRAIN --> EVAL["离线评测与门禁"]
    EVAL --> REG["模型注册与审批"]
    REG --> PKG["环境锁定与镜像"]
    PKG --> DEP["灰度部署"]
    DEP --> MON["性能、数据、质量监控"]
    MON --> FB["反馈与再训练"]
    FB --> DATA
```

MLOps 的核心不是某个工具，而是这条链能被复现、审计和自动化。

---

## 2. 贯穿案例：客户流失预测

### 2.1 业务定义

每天 02:00 对活跃客户评分：

$$
p_i=P(y_i=1\mid x_i)
$$

若 \(p_i\ge\tau\)，进入挽留名单。业务约束：

- 每天最多联系 2,000 人；
- 更在意找回高风险客户，但不希望骚扰大量低风险客户；
- 预测必须可解释；
- 不允许使用预测时尚不可得的未来信息；
- P95 API 延迟 < 100 ms。

### 2.2 决策指标而非单纯分类指标

一次联系成本 \(C_c\)，成功挽留收益 \(V_r\)。对样本 \(i\)：

$$
\operatorname{ExpectedValue}_i
=p_iP(\text{挽留成功}\mid x_i)V_r-C_c
$$

模型门槛不应只写“accuracy > 0.9”，还应包括：

- PR-AUC；
- Top-2000 Recall；
- 概率校准；
- 预期净收益；
- 不同用户群体的性能；
- 延迟与资源；
- 与当前生产模型的差异。

---

## 3. 数据契约：在训练之前阻止脏数据

### 3.1 Schema

```yaml
dataset: churn_features
version: 3
primary_key: customer_id
event_time: snapshot_at
label:
  name: churned_in_30d
  available_after_days: 30
columns:
  tenure_months:
    dtype: int64
    nullable: false
    min: 0
    max: 600
  monthly_spend:
    dtype: float64
    nullable: false
    min: 0
  plan_type:
    dtype: category
    allowed: [basic, pro, enterprise]
```

数据契约至少规定：

- 字段名和类型；
- 是否可空；
- 合法范围/类别；
- 主键唯一性；
- 时间语义；
- 标签何时可得；
- 数据所有者；
- 更新频率和延迟 SLA。

### 3.2 数据验证测试

```python
def validate_frame(df):
    assert df["customer_id"].notna().all()
    assert df["customer_id"].is_unique
    assert (df["tenure_months"] >= 0).all()
    assert (df["monthly_spend"] >= 0).all()
    assert set(df["plan_type"].dropna()).issubset(
        {"basic", "pro", "enterprise"}
    )
    assert df["snapshot_at"].max() <= PREDICTION_TIME
```

必须同时检查分布，而不只是类型：

- 行数突然少 80%；
- 缺失率从 2% 变 40%；
- 类别新增；
- 平均值或分位数突变；
- 标签率异常；
- 重复主键。

### 3.3 防止时间泄漏

若在 8 月 1 日做预测，所有特征必须在 8 月 1 日当时已知。

错误特征：

- “未来 30 天是否取消订阅”；
- 8 月 5 日才生成的客服结论；
- 用完整月份统计但预测发生在月中。

正确做法是为每条训练样本定义：

```text
observation window | prediction time | label window
过去 90 天         | 8 月 1 日       | 未来 30 天
```

### 3.4 数据版本

一个可复现的数据版本可以由：

- 不可变对象路径；
- 数据库快照时间；
- 查询 SQL 的 commit；
- 分区列表；
- 文件哈希；
- 特征流水线版本；

共同确定。

只记录 `train.csv` 这个文件名不够。

---

## 4. 训练—服务一致性

### 4.1 最危险的隐形错误

训练时：

```python
age_scaled = (age - train_mean) / train_std
```

线上却：

```python
age_scaled = (age - current_batch_mean) / current_batch_std
```

Shape 一样、API 不报错，但预测完全不在同一坐标系。

### 4.2 Pipeline 将预处理与模型绑定

```python
numeric = ["tenure_months", "monthly_spend", "tickets_90d"]
categorical = ["plan_type", "region"]

preprocess = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ),
    ]
)

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", LogisticRegression(max_iter=1000)),
])
```

保存整个 Pipeline，而不只保存最后的 LogisticRegression。

### 4.3 Feature Store 解决什么

Feature Store 的目标通常是：

- 复用特征定义；
- 提供离线历史值；
- 提供在线低延迟值；
- 保证 point-in-time correct；
- 记录血缘与 freshness。

它不是必需起点。小项目先用共享 Pipeline 与严格测试，也能建立一致性。

---

## 5. 项目目录：让实验代码可维护

```text
churn-ml/
├── README.md
├── pyproject.toml
├── configs/
│   ├── train.yaml
│   └── serving.yaml
├── src/churn_ml/
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── api.py
├── tests/
│   ├── test_data.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── artifacts/
│   └── README.md
└── Dockerfile
```

原则：

- Notebook 用于探索，稳定逻辑移入 `src/`；
- 配置与代码分离；
- 测试与实现同库；
- 大数据和模型制品不直接塞进普通 Git；
- README 写清楚训练、评测、服务与复现命令。

---

## 6. 配置与实验追踪

### 6.1 一次 Run 应记录

```yaml
run_id: churn-20260812-023015-a7c4
git_commit: a7c4f29
data_version: churn_snapshot_2026-07-31
feature_version: v5
split:
  train_end: 2026-05-31
  valid_month: 2026-06
  test_month: 2026-07
model:
  type: logistic_regression
  C: 0.5
  class_weight: balanced
seed: 42
environment_lock_hash: sha256:...
```

输出记录：

- train/valid/test 指标；
- 混淆矩阵、PR 曲线、校准曲线；
- 分群指标；
- 训练耗时、峰值内存/GPU；
- 模型文件哈希；
- 特征列表；
- 失败与备注。

### 6.2 Run、Model Version、Deployment 是三回事

- **Run**：一次训练实验；
- **Model Version**：注册的不可变模型制品；
- **Deployment**：某环境当前把多少流量导向哪个模型版本。

一个模型版本可能从未部署；一个部署也可同时包含 champion 与 canary 两个版本。

```mermaid
flowchart LR
    R1["Run 101"] --> M1["Model v7"]
    R2["Run 102"] --> M2["Model v8"]
    M1 --> P["Production 95%"]
    M2 --> C["Canary 5%"]
    P --> D["Deployment prod-20260812"]
    C --> D
```

---

## 7. 可复现训练入口

### 7.1 不依赖隐藏 Notebook 状态

训练命令应接收显式配置：

```bash
python -m churn_ml.train \
  --config configs/train.yaml \
  --data-version churn_snapshot_2026-07-31 \
  --output artifacts/run-20260812
```

### 7.2 随机性控制

```python
def seed_everything(seed):
    import os
    import random
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

设置 seed 不是绝对确定性的保证。还要记录：

- 依赖版本；
- 硬件；
- 算子确定性设置；
- 数据读取顺序；
- 分布式并行方式。

### 7.3 原子写入

模型先写临时文件并校验，再原子重命名到最终路径，避免进程中断留下“存在但损坏”的制品。每个制品计算哈希并生成 manifest。

```json
{
  "model_file": "model.joblib",
  "sha256": "...",
  "model_type": "sklearn_pipeline",
  "training_run": "churn-20260812-023015-a7c4",
  "input_schema_version": 3,
  "feature_version": 5,
  "threshold": 0.63
}
```

---

## 8. 测试金字塔

### 8.1 单元测试

小、快、确定：

```python
def test_negative_spend_is_rejected():
    row = valid_row()
    row["monthly_spend"] = -1
    with pytest.raises(ValueError):
        validate_request(row)

def test_unknown_category_does_not_crash(trained_pipeline):
    row = valid_frame()
    row.loc[0, "region"] = "new_region"
    proba = trained_pipeline.predict_proba(row)[:, 1]
    assert proba.shape == (1,)
```

### 8.2 数据测试

- Schema；
- null/range；
- 唯一性；
- 数据量；
- 分布；
- 时间边界；
- train/test 重叠；
- 标签可用时间。

### 8.3 模型测试

- 输出 shape；
- 概率在 \([0,1]\)；
- NaN/Inf；
- 同输入重复预测一致；
- 模型能过拟合极小数据集；
- 批预测和单条预测一致；
- 序列化前后结果一致。

### 8.4 集成与端到端测试

```mermaid
flowchart LR
    FIX["固定测试样本"] --> API["启动容器/API"]
    API --> PRED["发送请求"]
    PRED --> RESP["校验 Schema、概率、版本"]
    RESP --> LOG["校验 trace 与日志"]
```

### 8.5 非功能测试

- 负载与压力；
- 长时间稳定性；
- 冷启动；
- 故障恢复；
- 安全扫描；
- 依赖漏洞；
- 极端输入；
- 并发和超时。

---

## 9. 评测门禁：什么模型有资格注册

一个可执行的 gate：

```python
def promotion_gate(candidate, champion):
    checks = {
        "pr_auc": candidate.pr_auc >= champion.pr_auc - 0.002,
        "top2k_recall": candidate.top2k_recall >= champion.top2k_recall + 0.01,
        "ece": candidate.ece <= 0.03,
        "p95_latency_ms": candidate.p95_latency_ms <= 100,
        "artifact_size_mb": candidate.artifact_size_mb <= 500,
        "schema_tests": candidate.schema_tests_passed,
        "fairness_review": candidate.fairness_review_passed,
    }
    return all(checks.values()), checks
```

门禁失败要输出具体原因，不是一个“failed”。

### 9.1 阈值属于模型版本

模型输出概率，业务执行依赖阈值 \(\tau\)。阈值变化会改变 Precision、Recall、联系人数与收益，因此阈值必须：

- 在验证集上选择；
- 写入 manifest；
- 与模型一起评测；
- 上线后监控；
- 变更时走版本流程。

### 9.2 Slice 指标

总体指标可能掩盖问题。至少按：

- 新/老客户；
- 套餐；
- 地区；
- 渠道；
- 数据缺失情况；
- 高价值用户；

切片。切片样本量也要显示，避免对极小样本下结论。

---

## 10. 模型注册表与生命周期

模型状态可以是：

```text
candidate → validated → staging → production → archived
```

每个版本记录：

- 制品 URI 与哈希；
- 训练 Run；
- 指标；
- 输入/输出 Schema；
- 依赖与容器；
- 负责人；
- 审批；
- 已知限制；
- 部署历史。

> [!important] Registry 不是“一个存模型文件的文件夹”
> 它的价值在元数据、不可变版本、审批与部署血缘。

---

## 11. 打包与环境

### 11.1 依赖锁定

只写 `scikit-learn>=1` 可能导致下周构建出不同环境。生产发布应有：

- 精确 lock file；
- 基础镜像 digest；
- OS/架构；
- Python/CUDA/驱动兼容矩阵；
- 依赖许可证和漏洞扫描。

### 11.2 容器

概念性 Dockerfile：

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml lockfile ./
RUN install-from-lock lockfile

COPY src/ src/
COPY artifacts/model/ artifacts/model/

USER 10001
EXPOSE 8000
CMD ["python", "-m", "churn_ml.api"]
```

生产镜像还应：

- 不以 root 运行；
- 不包含训练数据和密钥；
- 使用小且受控的基础镜像；
- 有健康检查；
- 固定依赖；
- 生成 SBOM；
- 支持只读文件系统。

### 11.3 模型启动自检

服务启动时：

1. 读取 manifest；
2. 校验模型哈希；
3. 校验输入 Schema 版本；
4. 加载模型；
5. 对固定样本做 smoke test；
6. 自检通过后才 `ready=true`。

进程活着不等于模型可服务，所以 liveness 与 readiness 要分开。

---

## 12. 推理 API

### 12.1 输入输出协议

```json
{
  "customer_id": "c_1024",
  "tenure_months": 7,
  "monthly_spend": 199.0,
  "tickets_90d": 3,
  "plan_type": "pro",
  "region": "east"
}
```

响应：

```json
{
  "trace_id": "req-...",
  "churn_probability": 0.78,
  "decision": "contact",
  "threshold": 0.63,
  "model_version": "churn-v8"
}
```

### 12.2 FastAPI 风格核心

```python
class ChurnRequest(BaseModel):
    customer_id: str
    tenure_months: int = Field(ge=0, le=600)
    monthly_spend: float = Field(ge=0)
    tickets_90d: int = Field(ge=0)
    plan_type: Literal["basic", "pro", "enterprise"]
    region: str

@app.post("/predict")
def predict(req: ChurnRequest):
    frame = pd.DataFrame([req.model_dump()])
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "trace_id": current_trace_id(),
        "churn_probability": probability,
        "decision": "contact" if probability >= threshold else "skip",
        "threshold": threshold,
        "model_version": model_version,
    }
```

### 12.3 在线与批处理

本案例每天批量评分可能比逐条 API 更合适：

| 模式 | 优点 | 代价 |
|---|---|---|
| Batch | 吞吐高、成本低、易重跑 | 非实时 |
| Online API | 低延迟、实时决策 | 运维复杂、一致性要求高 |
| Streaming | 事件触发、较实时 | 状态与顺序复杂 |

架构选择应从业务时效反推，不能因为“API 更高级”就全部在线化。

---

## 13. 部署策略与回滚

### 13.1 常见策略

- Rolling：逐个替换实例；
- Blue/Green：两套环境切换；
- Canary：先给少量流量；
- Shadow：新模型接收复制流量但不影响用户；
- A/B：比较业务效果。

### 13.2 Canary 流程

```mermaid
sequenceDiagram
    participant CI as CI/CD
    participant C as Candidate
    participant P as Production
    participant M as Monitor
    CI->>C: 部署 v8，5% 流量
    C->>M: 延迟、错误、预测分布
    P->>M: v7 对照指标
    alt 门禁通过
        CI->>C: 25% → 50% → 100%
    else 指标异常
        CI->>C: 流量切回 v7
    end
```

### 13.3 回滚前置条件

- 上一版本镜像和模型仍可用；
- 数据/Schema 向后兼容；
- 数据库变更可逆；
- 路由切换经过演练；
- 告警能在用户大量受影响前触发；
- 回滚不依赖临时手工找文件。

---

## 14. 线上监控：四个层次

### 14.1 系统性能

- QPS；
- P50/P95/P99 延迟；
- 错误率；
- CPU/GPU/内存；
- 队列与超时；
- 冷启动；
- 依赖服务状态。

### 14.2 数据质量

- Schema 错误；
- null；
- 范围；
- 类别新增；
- freshness；
- 每个特征的分位数；
- 请求量；
- 训练支持范围之外的比例。

### 14.3 漂移

Population Stability Index：

$$
\operatorname{PSI}
=\sum_i
(p_i-q_i)\ln\frac{p_i}{q_i}
$$

\(p_i\) 是参考分布，\(q_i\) 是当前分布。PSI 是告警信号，不是“模型一定坏了”的证明。

还可使用：

- KS；
- Jensen-Shannon divergence；
- 类别频率变化；
- embedding drift；
- 预测概率分布。

### 14.4 模型与业务质量

真实标签可能延迟 30 天。要分两层：

- 即时代理：预测分布、输入覆盖、业务动作量；
- 延迟真实指标：PR-AUC、Recall、校准、挽留收益。

### 14.5 日志与隐私

每条预测建议带：

- trace_id；
- 时间；
- 模型/特征/Schema 版本；
- 预测与决策；
- 延迟；
- 错误码；

但不要默认记录完整个人敏感特征。日志应脱敏、限权、设保留期。

---

## 15. 漂移后不应自动盲目重训

漂移可能来自：

- 正常季节变化；
- 上游 Bug；
- 新产品上线；
- 用户行为改变；
- 恶意流量；
- 训练数据过旧。

正确流程：

```mermaid
flowchart TD
    A["漂移告警"] --> B["确认监控与上游是否故障"]
    B --> C["定位特征、群体、时间"]
    C --> D["检查真实性能/业务影响"]
    D --> E{"需要重训？"}
    E -- "否" --> F["调整规则或修复数据"]
    E -- "是" --> G["生成新数据版本"]
    G --> H["训练、评测、审批、灰度"]
```

自动化可以启动流水线，但新模型仍必须过同样的质量门禁。

---

## 16. CI/CD/CT

- CI：代码合并时跑 lint、单测、数据/模型小样本测试；
- CD：构建镜像、扫描、部署 staging/canary；
- CT：按条件或周期触发训练；
- Continuous Monitoring：持续评估系统和模型。

一个最小流水线：

```text
Pull Request
  → lint/type/unit
  → tiny training smoke test
  → build immutable image
  → integration/security scan
  → offline evaluation gate
  → register model
  → deploy staging
  → load test
  → canary
  → production / rollback
```

> [!warning] 不要在 CI 中偷偷使用生产数据或密钥
> 测试使用合成/脱敏 fixture；密钥由受控 secret manager 在运行时注入。

---

## 17. LLM 与生成模型的额外工程问题

传统分类模型以“请求”为主要单位；生成模型以“Token/像素/去噪步”为计算单位。

### 17.1 LLM

- Prompt 模板版本；
- Tokenizer、量化格式；
- input/output tokens；
- TTFT、TPOT；
- KV Cache；
- RAG 索引和权限版本；
- 工具调用审计；
- 提示注入与越狱；
- 答案忠实度。

### 17.2 图像生成

- Prompt、negative prompt；
- seed；
- Scheduler、steps、guidance；
- VAE/Text Encoder/Denoiser 组合版本；
- 水印与内容安全；
- 训练数据相似性检查；
- 生成资产来源记录。

### 17.3 共同原则

不能只写“模型 v3”。要能从一个输出追踪到：

```text
代码 + 配置 + 权重 + Tokenizer/Encoder + 数据/索引
+ Prompt + 推理参数 + 环境 + 安全策略
```

---

## 18. 成本与容量规划

### 18.1 分类 API

估算：

$$
\text{required replicas}
\approx
\frac{\text{peak QPS}\times\text{avg latency}}
{\text{target utilization}}
$$

若峰值 100 QPS、平均处理 0.02 s、目标利用率 0.6：

$$
\frac{100\times0.02}{0.6}\approx3.33
$$

至少 4 个同等实例，再考虑冗余。

### 18.2 LLM

分开估算：

- 每秒输入 Token；
- 每秒输出 Token；
- Prompt/输出长度分布；
- KV Cache 显存；
- 并发与 Batch；
- 模型权重显存；
- SLA 的 P95/P99。

平均长度会低估长尾请求，必须用真实分布压测。

### 18.3 优化顺序

1. 是否真的需要更大模型；
2. 能否批处理/缓存；
3. 输入能否缩短；
4. 是否可量化；
5. 模型蒸馏或级联；
6. 实例和调度优化；
7. 业务 SLA 是否合理。

---

## 19. 故障演练

至少演练：

- 模型文件损坏；
- 上游字段缺失；
- 新类别出现；
- 数据延迟；
- 依赖服务超时；
- GPU OOM；
- 流量暴涨；
- 错误版本发布；
- 监控失效；
- 回滚失败。

每次演练记录：

- 检测时间；
- 告警是否正确；
- 用户影响；
- 自动保护是否生效；
- 恢复时间；
- 根因与后续行动。

---

## 20. 从 0 到 1 的落地顺序

### 第 1 周：可复现

- 脚本化训练；
- 配置文件；
- 数据版本；
- 环境锁；
- Run manifest；
- 固定测试集。

### 第 2 周：可测试

- 数据契约；
- 单元/集成测试；
- 序列化一致性；
- 评测报告；
- 模型门禁。

### 第 3 周：可服务

- API 或批处理；
- 容器；
- readiness；
- 压测；
- 日志和 trace。

### 第 4 周：可运营

- Registry；
- 灰度与回滚；
- 数据/性能/质量监控；
- 告警；
- 故障演练；
- 反馈闭环。

---

## 21. 排错表

| 症状 | 可能原因 | 先查 |
|---|---|---|
| 本地好、线上差 | 预处理/版本不一致 | 固定样本端到端比对 |
| 无法复现实验 | 数据、依赖、seed 未记录 | Run manifest |
| 重启后预测变 | 模型文件或配置漂移 | hash、镜像 digest |
| API 偶发 500 | 极端输入、并发状态、依赖超时 | trace + 请求 Schema |
| P99 高、平均正常 | 长尾请求/排队 | 请求长度与队列分解 |
| 漂移告警很多 | 阈值不校准或季节性 | 历史回放 |
| 线上标签变差但输入没漂 | Concept drift | 分群性能、业务变化 |
| 新模型离线好线上差 | 选择偏差/反馈回路 | 曝光与标签机制 |
| 回滚后仍异常 | Schema/数据已不兼容 | 版本兼容矩阵 |
| LLM 成本暴涨 | Prompt/输出变长、重试 | Token 分布与 trace |

---

## 22. 项目验收清单

- [ ] 训练可以由一条命令从固定数据版本复现
- [ ] 模型、预处理、阈值和 Schema 一起发布
- [ ] 每个 Run 记录代码、数据、配置、环境和指标
- [ ] 数据测试能在训练前阻断坏数据
- [ ] 模型测试覆盖 Shape、数值、序列化和小样本过拟合
- [ ] 候选模型有明确且可执行的门禁
- [ ] 镜像和模型制品不可变且有哈希
- [ ] readiness 真正验证模型可预测
- [ ] 部署支持 canary 和快速回滚
- [ ] 监控覆盖系统、数据、漂移、模型和业务
- [ ] 日志可追踪且不会无控制泄露隐私
- [ ] 重训仍需评测和灰度，不会自动盲目上线
- [ ] 做过至少一次故障与回滚演练

---

> [!success] 本章结论
> 一个生产模型的定义不是“某个权重文件”，而是 **数据版本 + 特征逻辑 + 代码 + 配置 + 环境 + 权重 + 阈值 + 服务协议 + 监控规则**。当这条链可追踪、可测试、可回滚时，机器学习才从实验变成工程。

