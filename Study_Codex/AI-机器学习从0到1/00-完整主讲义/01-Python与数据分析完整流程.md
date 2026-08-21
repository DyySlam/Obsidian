---
title: Python 与数据分析完整流程
aliases: [Python数据分析完整讲义]
tags: [ai课程/python, ai课程/数据分析, 主讲义]
status: active
created: 2026-08-12
---

# Python 与数据分析完整流程

> [!abstract] 本章目标
> 从一个 CSV 文件出发，完成读取、检查、清洗、NumPy 向量化、Pandas 聚合、可视化、结果导出和可复现脚本。学完后不只会语法，而是能独立完成一次真实数据分析。

## 1. 项目问题

假设 customers.csv：

| customer_id | age | city | monthly_spend | churn |
|---|---:|---|---:|---:|
| C001 | 25 | 上海 | 168.0 | 0 |
| C002 | 缺失 | 北京 | 82.5 | 1 |
| C003 | 41 | 上海 | 230.0 | 0 |

目标：

1. 数据是否完整、重复、类型正确？
2. 不同城市消费和流失率如何？
3. 哪些结论可信，哪些只是描述性关联？
4. 如何把同样步骤稳定重复执行？

## 2. Python 在流程中的角色

```mermaid
flowchart LR
    A["CSV 文件"] --> B["Path + Pandas 读取"]
    B --> C["Schema 与质量检查"]
    C --> D["清洗与特征"]
    D --> E["NumPy 计算"]
    D --> F["Pandas 聚合"]
    E --> G["图表"]
    F --> G
    G --> H["CSV + PNG + Markdown 报告"]
```

### 2.1 变量、容器与控制流

```python
project_name = "customer-analysis"     # str
min_age = 18                           # int
missing_limit = 0.20                   # float
required = ["customer_id", "age", "city", "monthly_spend", "churn"]
schema = {"age": "float64", "city": "string", "churn": "int64"}

for column in required:
    if column not in df.columns:
        raise ValueError(f"缺少列: {column}")
```

- list：有序字段集合；
- dict：名称到规则的映射；
- tuple：固定组合；
- set：去重和集合运算；
- if/for：表达数据规则，不应把大量业务逻辑塞进一个循环。

### 2.2 函数把步骤变成可测试接口

```python
def validate_schema(df, required_columns):
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"缺少必要列: {missing}")
    return True


def safe_rate(numerator, denominator):
    if denominator == 0:
        return float("nan")
    return numerator / denominator
```

函数应有明确输入、输出和错误；读取文件、清洗、统计、绘图分别实现，便于单测和复用。

## 3. NumPy：Shape 与向量化

二维数组：

$$
X\in\mathbb R^{N\times D}
$$

$N$ 个样本、$D$ 个特征。若 1,000 位客户有 age、spend 两个数值特征：

$$
X:[1000,2]
$$

### 3.1 索引会改变 Shape

```python
x = np.arange(12).reshape(3, 4)  # [3,4]
x[:, 1].shape                    # [3]
x[:, 1:2].shape                  # [3,1]
```

模型若要求二维输入，$[N]$ 和 $[N,1]$ 不能混用。

### 3.2 广播

按列标准化：

$$
Z=\frac{X-\mu}{\sigma}
$$

```python
mu = X.mean(axis=0, keepdims=True)      # [1,D]
std = X.std(axis=0, keepdims=True)      # [1,D]
Z = (X - mu) / np.clip(std, 1e-8, None) # [N,D]
```

$[N,D]-[1,D]\to[N,D]$，广播从末尾维度对齐。

### 3.3 向量化而不是逐行 Python 循环

```python
# 慢且冗长
result = []
for value in spend:
    result.append((value - mean) / std)

# 一次数组运算
result = (spend - spend.mean()) / spend.std()
```

向量化把循环交给底层实现，通常更快，也更接近数学表达。

## 4. Pandas：读取时先不相信数据

```python
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/customers.csv")
df = pd.read_csv(
    DATA_PATH,
    dtype={"customer_id": "string", "city": "string"},
    na_values=["", "NA", "null", "-"],
)

print(df.shape)
print(df.info())
print(df.head())
print(df.isna().mean().sort_values(ascending=False))
print("重复行:", df.duplicated().sum())
```

> [!warning] 业务 ID 不是数值
> 00123 若被读成整数会变为 123。身份证、订单号、邮编等应按字符串读取。

## 5. 清洗顺序

1. 标准化列名；
2. 去完全重复；
3. 转换类型并识别非法值；
4. 检查范围；
5. 处理缺失；
6. 检查业务键唯一性；
7. 记录每步删除或修改了多少行。

```python
def clean_customers(raw):
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop_duplicates()

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["monthly_spend"] = pd.to_numeric(df["monthly_spend"], errors="coerce")
    df["churn"] = pd.to_numeric(df["churn"], errors="coerce")

    df.loc[~df["age"].between(0, 120), "age"] = pd.NA
    df.loc[df["monthly_spend"] < 0, "monthly_spend"] = pd.NA

    age_median = df["age"].median()
    df["age"] = df["age"].fillna(age_median)
    df = df.dropna(subset=["customer_id", "city", "monthly_spend", "churn"])
    df["churn"] = df["churn"].astype("int64")

    if not df["customer_id"].is_unique:
        raise ValueError("customer_id 不是唯一键")
    return df
```

缺失值不能无脑填均值。先问缺失机制、业务含义和后续任务；若要训练模型，填补参数只能在 train split 上拟合。

## 6. 聚合与连接

```python
summary = (
    df.groupby("city", as_index=False)
      .agg(
          customers=("customer_id", "nunique"),
          avg_spend=("monthly_spend", "mean"),
          churn_rate=("churn", "mean"),
      )
      .sort_values("churn_rate", ascending=False)
)
```

连接前检查键基数：

```python
joined = df.merge(
    city_info,
    on="city",
    how="left",
    validate="many_to_one",
    indicator=True,
)
assert (joined["_merge"] == "both").all()
```

validate 能阻止意外 many-to-many 造成行数爆炸。

## 7. 可视化

每张图只回答一个问题：

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(summary["city"], summary["churn_rate"])
ax.set(
    title="各城市客户流失率",
    xlabel="城市",
    ylabel="流失率",
)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig("reports/churn_rate_by_city.png", dpi=160)
plt.close(fig)
```

- 直方图：单变量分布；
- 箱线图：分组分布与异常值；
- 散点图：两个连续变量；
- 折线图：有顺序的时间；
- 条形图：类别比较。

截断纵轴、双 Y 轴、过度平滑和缺少样本量都可能误导。

## 8. 完整脚本结构

```text
project/
  data/raw/customers.csv
  data/processed/customers_clean.csv
  reports/
  src/
    load.py
    clean.py
    analyze.py
    visualize.py
    main.py
  tests/
  pyproject.toml
  README.md
```

main.py 只负责串联：

```python
def main():
    raw = load_data(DATA_PATH)
    validate_schema(raw, REQUIRED_COLUMNS)
    clean = clean_customers(raw)
    summary = build_summary(clean)
    save_outputs(clean, summary)
    plot_summary(summary)

if __name__ == "__main__":
    main()
```

## 9. 最终验收

- [ ] 新环境能按 README 运行
- [ ] 原始数据不被覆盖
- [ ] 每个清洗规则有理由和计数
- [ ] Shape、dtype、缺失、重复、范围均检查
- [ ] 图表有标题、单位、样本量和输出路径
- [ ] 输出 CSV 不保存多余索引
- [ ] 固定随机数使用显式 Generator
- [ ] 不把相关性写成因果
- [ ] 至少为 schema 和关键清洗规则写测试

下一章：[[AI-机器学习从0到1/00-完整主讲义/02-机器学习数学完整主线|机器学习数学完整主线]]。
