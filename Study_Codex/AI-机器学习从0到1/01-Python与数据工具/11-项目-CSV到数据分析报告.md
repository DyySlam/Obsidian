---
title: 项目：从 CSV 到数据分析报告
aliases:
  - 11-项目-CSV到数据分析报告
tags:
  - ai课程/python
  - ai课程/项目
  - ai课程/第4周
status: reference
created: 2026-08-12
estimated_hours: 8-12
---

# 项目：从 CSV 到数据分析报告

## 项目目标

从一份带有真实脏数据特征的客户行为 CSV 出发，完成：

```text
生成原始数据
→ 读取与结构检查
→ 数据质量审计
→ 清洗与验证
→ 描述统计与分组分析
→ 可视化
→ 输出处理数据和 Markdown 报告
```

本项目不训练机器学习模型。重点是建立可靠的数据工作流；错误数据上的高级模型不会产生可靠结论。

前置章节：

- [[01-Python与机器学习环境]]
- [[04-函数模块与异常处理]]
- [[06-NumPy数组与向量化]]
- [[07-NumPy广播索引与随机数]]
- [[08-Pandas数据读取与清洗]]
- [[09-数据可视化]]
- [[10-Git调试配置与可复现性]]

## 1. 业务问题

假设你在分析一个线上产品的客户行为。业务希望了解：

1. 数据是否足以支持分析？
2. 用户年龄、收入、访问次数和月消费的分布如何？
3. 各城市和获客渠道的购买率是否有差异？
4. 哪些数据质量问题会影响后续建模？
5. 应该如何构建供下一模块使用的干净表格？

> [!important] 分析边界
> 这是观察性数据。发现某渠道购买率更高，不代表该渠道导致购买；用户构成、投放策略和时间可能同时影响结果。

## 2. 成功标准

### 最低交付

- [ ] 原始 CSV 数据文件。
- [ ] 可从固定 seed 重新生成数据的脚本。
- [ ] 原始数据审计表。
- [ ] 清洗函数及清洗前后行数记录。
- [ ] 至少 4 张有标题、轴标签和单位的图。
- [ ] 至少 2 个分组汇总表。
- [ ] 处理后的 CSV。
- [ ] 一篇结构化 Markdown 分析报告。
- [ ] README 中的运行步骤。
- [ ] 环境和依赖记录。

### 验收标准

- 原始文件不会被覆盖。
- 同一 seed 生成同一份数据。
- 每条清洗规则都有理由和影响行数。
- 结论能追溯到表或图。
- 报告明确区分事实、解释和假设。
- 不泄露隐私或密钥。
- 在全新进程中能从头运行。

## 3. 建议目录

```text
customer-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   └── customers.csv
│   └── processed/
│       └── customers_clean.csv
├── reports/
│   ├── analysis.md
│   └── figures/
├── src/
│   ├── generate_data.py
│   └── analyze.py
└── tests/
    └── test_cleaning.py
```

## 4. 数据字典

| 列 | 类型 | 含义 | 合法范围/类别 |
|---|---|---|---|
| `user_id` | string | 用户唯一标识 | 非空、唯一 |
| `age` | numeric | 用户年龄 | 0～120 或缺失 |
| `city` | category | 所在城市 | 上海、北京、深圳、杭州、未知 |
| `channel` | category | 获客渠道 | organic、ads、referral、未知 |
| `income` | numeric | 年收入，元 | ≥0 或缺失 |
| `visits` | integer | 观察期访问次数 | ≥0 |
| `monthly_spend` | numeric | 月消费，元 | ≥0 |
| `signup_date` | date | 注册日期 | 合法日期 |
| `purchased` | integer | 是否购买 | 0、1 |

行粒度：每行应代表一个唯一用户在观察窗口结束时的汇总信息。

## 5. 环境

在项目目录创建独立环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib
python -m pip freeze > requirements.txt
```

`.gitignore`：

```gitignore
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
reports/figures/
data/raw/
data/processed/
```

如果希望项目完全自包含，可提交一个小型、无隐私的合成 CSV；此时不必忽略 `data/raw/`。二选一后在 README 中说清楚。

## 6. 生成带问题的原始数据

将以下代码保存为 `src/generate_data.py`。它会生成 500 个基础样本，然后注入重复、缺失、非法年龄、负收入和不统一类别。

```python
from pathlib import Path
import csv
import numpy as np


SEED = 20260812
NUM_USERS = 500
OUTPUT_PATH = Path("data/raw/customers.csv")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_rows(seed=SEED, num_users=NUM_USERS):
    rng = np.random.default_rng(seed)

    user_ids = np.array([f"U{index:05d}" for index in range(num_users)])
    ages = np.clip(rng.normal(36, 11, size=num_users).round(), 18, 75)
    cities = rng.choice(
        ["上海", "北京", "深圳", "杭州"],
        size=num_users,
        p=[0.35, 0.28, 0.22, 0.15],
    )
    channels = rng.choice(
        ["organic", "ads", "referral"],
        size=num_users,
        p=[0.45, 0.35, 0.20],
    )
    income = rng.lognormal(mean=11.0, sigma=0.45, size=num_users)
    visits = rng.poisson(lam=6, size=num_users)

    channel_effect = np.select(
        [channels == "organic", channels == "ads", channels == "referral"],
        [0.0, 0.25, 0.45],
    )
    city_effect = np.where(cities == "深圳", 0.20, 0.0)
    logits = -2.2 + 0.15 * visits + channel_effect + city_effect
    probabilities = sigmoid(logits)
    purchased = rng.binomial(1, probabilities)

    base_spend = rng.gamma(shape=2.0, scale=180.0, size=num_users)
    monthly_spend = base_spend * (0.25 + 1.75 * purchased)

    start = np.datetime64("2024-01-01")
    signup_offsets = rng.integers(0, 730, size=num_users)
    signup_dates = start + signup_offsets.astype("timedelta64[D]")

    rows = []
    for index in range(num_users):
        rows.append(
            {
                "user_id": user_ids[index],
                "age": str(int(ages[index])),
                "city": cities[index],
                "channel": channels[index],
                "income": f"{income[index]:.2f}",
                "visits": str(int(visits[index])),
                "monthly_spend": f"{monthly_spend[index]:.2f}",
                "signup_date": str(signup_dates[index]),
                "purchased": str(int(purchased[index])),
            }
        )

    # 注入可审计的问题。
    rows[5]["income"] = ""
    rows[17]["income"] = "unknown"
    rows[31]["age"] = "-4"
    rows[44]["age"] = "999"
    rows[78]["income"] = "-1000"
    rows[92]["city"] = " 上海 "
    rows[105]["channel"] = "ADS"
    rows[133]["signup_date"] = "not-a-date"
    rows[155]["purchased"] = "?"
    rows.append(rows[12].copy())
    rows.append(rows[28].copy())

    return rows


def write_csv(rows, output_path=OUTPUT_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = generate_rows()
    write_csv(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
```

关键 Shape：

```text
基础用户数                     [N] = [500]
每个一维属性                   [N]
添加 2 条重复后 CSV 行数            502
模型化分析前，表格 Shape 预期   [502,9]
```

运行：

```bash
python src/generate_data.py
```

## 7. 先写审计假设

在运行清洗前，先在报告中写出预期：

- 行数应为 502，列数应为 9。
- 有 2 条完全重复行。
- `user_id` 因重复而不唯一。
- `income` 至少有缺失/无法解析与负值。
- `age` 至少有两个非法范围。
- `city` 和 `channel` 存在格式不统一。
- `signup_date` 存在无法解析日期。
- `purchased` 存在无法解析标签。

这样做可以避免看到结果后才临时改变验收口径。

## 8. 读取与审计

`src/analyze.py` 的第一部分：

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


RAW_PATH = Path("data/raw/customers.csv")
PROCESSED_PATH = Path("data/processed/customers_clean.csv")
FIGURE_DIR = Path("reports/figures")
REPORT_PATH = Path("reports/analysis.md")


def load_raw_data(path):
    return pd.read_csv(
        path,
        dtype={
            "user_id": "string",
            "city": "string",
            "channel": "string",
        },
        na_values=["", "NA", "N/A", "unknown", "?"],
        keep_default_na=True,
    )


def audit_data(df):
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_user_ids": int(
            df.duplicated(subset=["user_id"], keep=False).sum()
        ),
        "missing": {
            column: int(count)
            for column, count in df.isna().sum().items()
        },
        "dtypes": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
    }
```

不要把 `df.info()` 作为唯一审计输出，因为它主要打印到控制台，不便保存为结构化结果。

## 9. 清洗函数

```python
REQUIRED_COLUMNS = [
    "user_id",
    "age",
    "city",
    "channel",
    "income",
    "visits",
    "monthly_spend",
    "signup_date",
    "purchased",
]


def clean_data(raw):
    missing_columns = set(REQUIRED_COLUMNS) - set(raw.columns)
    if missing_columns:
        raise ValueError(f"缺少必要列: {sorted(missing_columns)}")

    df = raw[REQUIRED_COLUMNS].copy()
    counts = {"input_rows": len(df)}

    df["user_id"] = df["user_id"].str.strip()
    df["city"] = df["city"].str.strip()
    df["channel"] = df["channel"].str.strip().str.lower()

    for column in ["age", "income", "visits", "monthly_spend", "purchased"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["signup_date"] = pd.to_datetime(
        df["signup_date"],
        errors="coerce",
        utc=True,
    )

    before = len(df)
    df = df.drop_duplicates()
    counts["exact_duplicates_removed"] = before - len(df)

    valid_ranges = (
        (df["age"].between(0, 120) | df["age"].isna())
        & (df["income"].ge(0) | df["income"].isna())
        & (df["visits"].ge(0) | df["visits"].isna())
        & (df["monthly_spend"].ge(0) | df["monthly_spend"].isna())
    )
    counts["invalid_range_rows_removed"] = int((~valid_ranges).sum())
    df = df.loc[valid_ranges].copy()

    valid_target = df["purchased"].isin([0, 1])
    counts["missing_or_invalid_target_rows_removed"] = int((~valid_target).sum())
    df = df.loc[valid_target].copy()

    allowed_cities = {"上海", "北京", "深圳", "杭州"}
    df.loc[~df["city"].isin(allowed_cities), "city"] = "未知"

    allowed_channels = {"organic", "ads", "referral"}
    df.loc[~df["channel"].isin(allowed_channels), "channel"] = "未知"

    df["income_missing"] = df["income"].isna().astype("int8")
    df["signup_date_missing"] = df["signup_date"].isna().astype("int8")

    # 本项目只做描述分析，暂用全体干净数据中位数填充。
    # 进入预测建模后，必须只用训练集拟合填充值。
    df["income"] = df["income"].fillna(df["income"].median())
    df["age"] = df["age"].fillna(df["age"].median())

    df["purchased"] = df["purchased"].astype("int8")
    df["visits"] = df["visits"].astype("int64")

    counts["output_rows"] = len(df)
    return df.reset_index(drop=True), counts
```

> [!warning] 描述分析与预测建模的差异
> 本项目没有训练/验证/测试集，目标是描述这份数据，因此用全体清洗后数据做描述统计。进入机器学习模块后，任何从分布学习的填充、缩放、编码和异常阈值都必须只在训练集拟合。

## 10. 清洗后不变量

```python
def validate_clean_data(df):
    if df["user_id"].isna().any():
        raise ValueError("user_id 仍有缺失")
    if not df["user_id"].is_unique:
        raise ValueError("user_id 仍不唯一")
    if not df["age"].between(0, 120).all():
        raise ValueError("age 仍有非法范围")
    if not df["income"].ge(0).all():
        raise ValueError("income 仍有负值")
    if not df["visits"].ge(0).all():
        raise ValueError("visits 仍有负值")
    if not df["monthly_spend"].ge(0).all():
        raise ValueError("monthly_spend 仍有负值")
    if not set(df["purchased"].unique()) <= {0, 1}:
        raise ValueError("标签不是二分类 0/1")
```

这些检查是数据管道的合同，不是可有可无的调试输出。

## 11. 分析表

### 城市汇总

```python
city_summary = (
    clean.groupby("city", dropna=False)
         .agg(
             users=("user_id", "nunique"),
             purchase_rate=("purchased", "mean"),
             median_income=("income", "median"),
             median_spend=("monthly_spend", "median"),
         )
         .reset_index()
         .sort_values("purchase_rate", ascending=False)
)
```

### 渠道汇总

```python
channel_summary = (
    clean.groupby("channel", dropna=False)
         .agg(
             users=("user_id", "nunique"),
             purchase_rate=("purchased", "mean"),
             mean_visits=("visits", "mean"),
             median_spend=("monthly_spend", "median"),
         )
         .reset_index()
         .sort_values("purchase_rate", ascending=False)
)
```

购买率是二元标签均值。比较组间差异时必须同时阅读 `users`，避免对小样本组过度解释。

## 12. 四张基础图

```python
def save_figures(clean, figure_dir):
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(clean["age"], bins=20, edgecolor="white")
    ax.set(title="用户年龄分布", xlabel="年龄（岁）", ylabel="用户数")
    fig.tight_layout()
    fig.savefig(figure_dir / "age_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.log1p(clean["income"]), bins=25, edgecolor="white")
    ax.set(title="用户收入对数分布", xlabel="log(1 + 年收入)", ylabel="用户数")
    fig.tight_layout()
    fig.savefig(figure_dir / "income_log_distribution.png", dpi=160)
    plt.close(fig)

    channel_rates = (
        clean.groupby("channel")["purchased"]
             .agg(["mean", "count"])
             .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(channel_rates.index, channel_rates["mean"])
    ax.set(title="各渠道购买率", xlabel="购买率", ylabel="渠道")
    ax.bar_label(
        bars,
        labels=[
            f"{rate:.1%} (n={count})"
            for rate, count in zip(channel_rates["mean"], channel_rates["count"])
        ],
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "channel_purchase_rate.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = clean["purchased"].map({0: "tab:blue", 1: "tab:orange"})
    ax.scatter(
        clean["visits"],
        clean["monthly_spend"],
        c=colors,
        alpha=0.55,
        s=24,
    )
    ax.set(
        title="访问次数与月消费",
        xlabel="观察期访问次数",
        ylabel="月消费（元）",
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "visits_vs_spend.png", dpi=160)
    plt.close(fig)
```

第四张图颜色表达是否购买，但当前没有自动图例。作为练习，请使用自定义 legend handle 或拆成两次 `scatter`，让图例清楚显示类别。

## 13. 生成 Markdown 报告

```python
def markdown_table(df):
    # pandas.to_markdown 可能需要 tabulate；这里手工生成简单表。
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(raw_audit, clean_audit, cleaning_counts, city_summary, channel_summary):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report = f"""---
title: 客户行为数据分析报告
tags:
  - 数据分析
  - 项目
created: 2026-08-12
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、数值例子、Shape、代码与训练—推理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# 客户行为数据分析报告

## 摘要

本报告分析一份合成客户行为数据。数据用于学习流程，不代表真实业务总体。

## 数据质量

- 原始 Shape：`[{raw_audit['rows']}, {raw_audit['columns']}]`
- 清洗后 Shape：`[{clean_audit['rows']}, {clean_audit['columns']}]`
- 原始完全重复行：{raw_audit['duplicate_rows']}
- 移除完全重复：{cleaning_counts['exact_duplicates_removed']}
- 移除非法范围：{cleaning_counts['invalid_range_rows_removed']}
- 移除缺失/非法标签：{cleaning_counts['missing_or_invalid_target_rows_removed']}

## 城市汇总

{markdown_table(city_summary.round(3))}

## 渠道汇总

{markdown_table(channel_summary.round(3))}

## 图表

![[reports/figures/age_distribution.png|700]]

![[reports/figures/income_log_distribution.png|700]]

![[reports/figures/channel_purchase_rate.png|700]]

![[reports/figures/visits_vs_spend.png|700]]

## 结论

1. 在这里写数据直接支持的事实。
2. 在这里写合理但尚未验证的解释，并标记为假设。
3. 在这里写下一步需要收集的数据或实验。

## 局限性

- 数据为合成数据。
- 观察性关联不能证明因果。
- 缺失机制由生成脚本人为设置。
- 尚未进行统计推断或预测建模。
"""

    REPORT_PATH.write_text(report, encoding="utf-8")
```

> [!warning] Obsidian 嵌入路径
> 如果报告所在项目文件夹不在当前 Obsidian vault 内，`![[...]]` 无法解析。可以把项目放入 vault，或改用相对 Markdown 图片链接。

## 14. 主流程

```python
def main():
    raw = load_raw_data(RAW_PATH)
    raw_audit = audit_data(raw)

    clean, cleaning_counts = clean_data(raw)
    validate_clean_data(clean)
    clean_audit = audit_data(clean)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_PATH, index=False, encoding="utf-8")

    city_summary = (
        clean.groupby("city", dropna=False)
             .agg(
                 users=("user_id", "nunique"),
                 purchase_rate=("purchased", "mean"),
                 median_income=("income", "median"),
                 median_spend=("monthly_spend", "median"),
             )
             .reset_index()
             .sort_values("purchase_rate", ascending=False)
    )

    channel_summary = (
        clean.groupby("channel", dropna=False)
             .agg(
                 users=("user_id", "nunique"),
                 purchase_rate=("purchased", "mean"),
                 mean_visits=("visits", "mean"),
                 median_spend=("monthly_spend", "median"),
             )
             .reset_index()
             .sort_values("purchase_rate", ascending=False)
    )

    save_figures(clean, FIGURE_DIR)
    write_report(
        raw_audit,
        clean_audit,
        cleaning_counts,
        city_summary,
        channel_summary,
    )

    print(json.dumps(cleaning_counts, ensure_ascii=False, indent=2))
    print(f"processed data: {PROCESSED_PATH}")
    print(f"report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
```

运行：

```bash
python src/generate_data.py
python src/analyze.py
```

## 15. 测试清洗逻辑

`tests/test_cleaning.py` 可以先用标准 `unittest`，无需额外测试框架：

```python
import unittest
import pandas as pd

from src.analyze import clean_data, validate_clean_data


class CleaningTest(unittest.TestCase):
    def test_duplicate_and_invalid_rows_are_removed(self):
        raw = pd.DataFrame(
            [
                {
                    "user_id": "U1",
                    "age": "20",
                    "city": " 上海 ",
                    "channel": "ADS",
                    "income": "10000",
                    "visits": "3",
                    "monthly_spend": "100",
                    "signup_date": "2025-01-01",
                    "purchased": "1",
                },
                {
                    "user_id": "U1",
                    "age": "20",
                    "city": " 上海 ",
                    "channel": "ADS",
                    "income": "10000",
                    "visits": "3",
                    "monthly_spend": "100",
                    "signup_date": "2025-01-01",
                    "purchased": "1",
                },
                {
                    "user_id": "U2",
                    "age": "999",
                    "city": "北京",
                    "channel": "organic",
                    "income": "20000",
                    "visits": "2",
                    "monthly_spend": "50",
                    "signup_date": "2025-02-01",
                    "purchased": "0",
                },
            ]
        )

        clean, counts = clean_data(raw)
        validate_clean_data(clean)

        self.assertEqual(len(clean), 1)
        self.assertEqual(counts["exact_duplicates_removed"], 1)
        self.assertEqual(counts["invalid_range_rows_removed"], 1)
        self.assertEqual(clean.loc[0, "city"], "上海")
        self.assertEqual(clean.loc[0, "channel"], "ads")


if __name__ == "__main__":
    unittest.main()
```

运行：

```bash
python -m unittest discover -s tests -v
```

## 16. 报告写作模板

每个主要结论使用三层表达：

### 事实

图表或统计直接显示什么？

```text
渠道 A 在当前数据中的购买率为 x%，样本量为 n。
```

### 解释

可能为什么？明确标记未经验证：

```text
一种可能解释是该渠道用户意图更强，但当前数据无法排除用户构成差异。
```

### 下一步

需要怎样验证？

```text
控制注册时间、城市和访问次数后建模比较，或设计随机实验评估渠道增量效果。
```

避免写成：

```text
渠道 A 导致用户购买。
```

## 17. 必做分析问题

1. 原始数据有哪些质量问题？各影响多少行？
2. 清洗前后 Shape 如何变化？每次变化的原因是什么？
3. 年龄和收入分布是否对称？均值与中位数谁更有代表性？
4. 各城市/渠道购买率和样本量分别是多少？
5. 访问次数与月消费的关系是否因 `purchased` 而不同？
6. 缺失收入的用户与非缺失用户，购买率是否不同？
7. 哪些字段可能在后续模型中产生泄漏或不公平风险？
8. 这份数据无法回答哪些业务问题？

## 18. 进阶任务

- 为数值列建立 1%、50%、99% 分位数表。
- 对渠道购买率计算置信区间。
- 对每张图写一句无因果夸大的结论。
- 记录原始文件 SHA-256 校验和。
- 让输出目录包含运行时间和配置。
- 添加命令行参数 `--seed`、`--input`、`--output`。
- 为缺列、空表、全缺失列、重复主键添加测试。
- 比较平均数与中位数对极端消费值的敏感性。

## 19. 常见失败模式

> [!bug] 覆盖原始 CSV
> 处理结果必须写入 `data/processed/`，原始数据保持只读。

> [!bug] 只输出图，没有数据质量记录
> 图表前先记录行粒度、Shape、缺失、重复、类型和范围。

> [!bug] 静默删除异常
> 每个过滤步骤必须记录影响行数；重大异常应回查来源。

> [!bug] 把合成机制当业务真相
> 生成脚本人为设置了变量关系，目的是练习流程，不代表真实消费者行为。

> [!bug] 重启后无法运行
> 清空内存，在项目根目录按 README 命令从头执行。

> [!bug] 结论没有样本量
> 比例比较必须同时报告组大小。

## 20. 最终自评

### 代码与复现

- [ ] 环境隔离并记录依赖。
- [ ] 固定 seed，可重建原始合成数据。
- [ ] 路径使用 `pathlib.Path`，没有硬编码个人绝对路径。
- [ ] 稳定逻辑在函数或模块中。
- [ ] 全新进程能从头执行。

### 数据质量

- [ ] 明确一行数据的含义和主键。
- [ ] 检查并记录缺失、重复、类型、范围和类别。
- [ ] 原始数据未被修改。
- [ ] 清洗后不变量通过验证。
- [ ] 每项清洗都有原因和计数。

### 分析与可视化

- [ ] 至少两个分组汇总表。
- [ ] 至少四张合格图。
- [ ] 图表带标题、单位、样本量或必要图注。
- [ ] 事实、解释和假设分开。
- [ ] 局限性和下一步明确。

### 完成判定

> [!success]
> 当你能删除所有生成结果，只保留源码、配置和说明，然后一条条按 README 重新得到相同结构的 CSV、图和报告，本模块才真正完成。

## 下一模块

[[AI-机器学习从0到1/02-机器学习数学/README|02-机器学习数学-模块导航]]
