---
title: Pandas 数据读取与清洗
aliases:
  - 08-Pandas数据读取与清洗
tags:
  - ai课程/python
  - ai课程/pandas
  - ai课程/第4周
status: reference
created: 2026-08-12
verified_with:
  - pandas 3.0.4 官方文档
---

> [!note] 参考知识卡片
> 本页仅用于快速补查，不是连续课程主章节。完整解释、实例与数据处理闭环见 [[AI-机器学习从0到1/00-完整主讲义/01-Python与数据分析完整流程|Python 与数据分析完整流程]]。

# Pandas 数据读取与清洗

## 学习目标

- 理解 `Series`、`DataFrame`、行、列、索引和 dtype。
- 安全读取 CSV，并完成结构、类型、缺失值和重复值审计。
- 掌握列选择、行过滤、排序、新列构造和分组聚合。
- 理解缺失值删除与填充的选择依据。
- 能安全合并两个表，并检查连接基数和结果行数。
- 把干净表格转换为 NumPy 特征矩阵与标签向量。

前置：[[07-NumPy广播索引与随机数]]  
关联：[[AI-机器学习从0到1/03-经典机器学习/02-数据划分预处理与数据泄漏|数据划分预处理与数据泄漏]]、[[AI-机器学习从0到1/03-经典机器学习/16-项目-结构化数据预测系统|项目-结构化数据预测系统]]  
模块导航：[[AI-机器学习从0到1/01-Python与数据工具/README|01-Python与数据工具-模块导航]]

> [!note] 环境核对
> 本章接口已按 2026-08-12 的 pandas 3.0.4 官方文档核对；当前系统 Python 尚未安装 pandas，因此代码需要在 [[01-Python与机器学习环境#4. 创建课程虚拟环境|课程虚拟环境]] 中安装后运行。

## 1. DataFrame 是带标签的二维表

```python
import pandas as pd

df = pd.DataFrame(
    {
        "user_id": [101, 102, 103],
        "age": [23, 35, 29],
        "city": ["上海", "北京", "上海"],
        "purchased": [0, 1, 1],
    }
)

print(df)
print(df.shape)   # (3, 4)
print(df.columns)
print(df.dtypes)
```

Shape：

```text
DataFrame [N, C] = [3, 4]
N：行数，通常对应样本数
C：列数，包含 ID、特征、标签及其他元数据
```

一列通常是 `Series`：

```python
ages = df["age"]
print(type(ages))   # pandas.Series
print(ages.shape)   # (3,)
```

选择多列仍然得到 `DataFrame`：

```python
features = df[["age", "city"]]
print(features.shape)  # (3, 2)
```

> [!important] 单中括号与双中括号
> `df["age"]` 得到一维 Series `[N]`；`df[["age"]]` 得到二维 DataFrame `[N,1]`。这与 NumPy 中 `x[:,1]` 和 `x[:,1:2]` 的 Shape 差异相呼应。

## 2. 读取 CSV 时不要直接相信数据

```python
from pathlib import Path
import pandas as pd

data_path = Path("data/raw/customers.csv")

df = pd.read_csv(
    data_path,
    usecols=["user_id", "age", "city", "income", "purchased"],
    dtype={
        "user_id": "string",
        "city": "string",
        "purchased": "Int64",
    },
    na_values=["", "NA", "N/A", "unknown", "?"],
    encoding="utf-8",
)
```

重要参数：

| 参数 | 作用 |
|---|---|
| `usecols` | 只读需要的列，降低内存并暴露列名变化 |
| `dtype` | 显式指定关键列类型，避免 ID 被当数字 |
| `na_values` | 声明业务中的缺失标记 |
| `parse_dates` | 指定日期列并尝试解析 |
| `nrows` | 调试时只读前若干行 |
| `chunksize` | 大文件分块迭代 |
| `on_bad_lines="error"` | 遇到结构异常行时失败，而不是默默丢弃 |

[pandas `read_csv` 官方参考](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.read_csv.html)

> [!warning]
> 邮编、手机号、用户 ID 即使全由数字组成，也通常是标识符而不是可计算数值。将它们读取为字符串可以保留前导零，并阻止模型误把编号大小当作连续含义。

## 3. 数据审计的固定顺序

每次拿到新表，先执行审计，再开始画图或建模：

```python
print("shape:", df.shape)
print("columns:", df.columns.tolist())
print(df.head())
print(df.sample(min(5, len(df)), random_state=42))
print(df.dtypes)
print(df.info())
print(df.describe(include="all").T)
print("missing:\n", df.isna().sum().sort_values(ascending=False))
print("duplicate rows:", df.duplicated().sum())
```

审计问题：

1. 一行究竟代表用户、订单还是一次点击？
2. 主键是否应该唯一？
3. 标签列的定义和时间点是什么？
4. 每列的单位是什么？
5. 缺失表示未知、不适用、未发生还是采集失败？
6. 数据时间范围和时区是什么？
7. 是否存在训练时不可能获得的未来信息？

> [!danger] 先明确“一行是什么”
> 如果一个用户有多行订单，却把订单行随机拆进训练集和测试集，同一用户的信息可能同时出现在两边，造成严重数据泄漏。

## 4. 选择行列：`loc` 与 `iloc`

### 按标签选择 `loc`

```python
selected = df.loc[
    df["age"] >= 18,
    ["user_id", "age", "city"],
]
```

### 按位置选择 `iloc`

```python
first_rows = df.iloc[:5, :3]
```

- `loc[行条件, 列名]`：按索引标签和列名。
- `iloc[行位置, 列位置]`：按整数位置。

组合条件：

```python
adults_in_shanghai = df.loc[
    (df["age"] >= 18) & (df["city"] == "上海")
]
```

字符串筛选：

```python
allowed_cities = ["上海", "北京"]
selected = df.loc[df["city"].isin(allowed_cities)]
```

缺失筛选：

```python
missing_income = df.loc[df["income"].isna()]
known_income = df.loc[df["income"].notna()]
```

## 5. 类型转换与字符串清洗

### 去除文本空格并统一大小写

```python
df = df.assign(
    city=df["city"].str.strip(),
    channel=df["channel"].str.strip().str.lower(),
)
```

### 数值转换

```python
df = df.assign(
    age=pd.to_numeric(df["age"], errors="coerce"),
    income=pd.to_numeric(df["income"], errors="coerce"),
)
```

`errors="coerce"` 会把无法解析的值变为缺失值。之后必须统计新增缺失数量，不能把转换失败当作已经解决。

```python
before = df["age"].isna().sum()
converted = pd.to_numeric(df["age"], errors="coerce")
after = converted.isna().sum()
print("转换新增缺失:", after - before)
df["age"] = converted
```

### 日期转换

```python
df["signup_at"] = pd.to_datetime(df["signup_at"], errors="coerce", utc=True)
df["signup_year"] = df["signup_at"].dt.year
df["signup_month"] = df["signup_at"].dt.month
```

## 6. 缺失值不是一个纯技术问题

先统计：

```python
missing_count = df.isna().sum()
missing_ratio = df.isna().mean().sort_values(ascending=False)
```

再根据含义选择策略。

### 删除

只在缺失样本极少、缺失机制可以接受且不会显著改变分布时考虑：

```python
clean = df.dropna(subset=["purchased"])
```

标签缺失通常无法用于监督训练，可以删除或单独留作无标签数据。官方 `dropna` 支持按行/列、`how`、`thresh` 和 `subset` 控制删除范围。[pandas `dropna` 官方参考](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.dropna.html)

### 固定值填充

```python
df = df.assign(city=df["city"].fillna("未知"))
```

### 统计量填充

```python
median_income = df["income"].median()
df = df.assign(income=df["income"].fillna(median_income))
```

### 缺失指示器

```python
df["income_missing"] = df["income"].isna().astype("int8")
df["income"] = df["income"].fillna(median_income)
```

这让模型有机会利用“是否缺失”本身的信息。

> [!danger] 填充值只能从训练集学习
> 中位数、均值、众数和类别词表都属于从数据拟合出的参数。建模时应先切分数据，再在训练集上计算，并复用于验证集和测试集。

`fillna` 支持用标量、字典、Series 或 DataFrame 按列填充。[pandas `fillna` 官方参考](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.fillna.html)

## 7. 重复值与主键

整行重复：

```python
duplicate_rows = df.duplicated()
print(duplicate_rows.sum())
df_no_exact_duplicates = df.drop_duplicates()
```

主键重复：

```python
duplicate_ids = df.duplicated(subset=["user_id"], keep=False)
print(df.loc[duplicate_ids].sort_values("user_id"))
```

不要一看到重复就删除。重复可能表示：

- 完全重复导入，应去重。
- 同一用户多次合法事件，不应去重。
- 上游主键错误，需要回查数据来源。
- 快照表中的多日记录，需要加日期形成复合主键。

## 8. 排序与新列构造

```python
df_sorted = df.sort_values(
    ["city", "income"],
    ascending=[True, False],
)
```

向量化构造新列：

```python
df = df.assign(
    annual_spend=df["monthly_spend"] * 12,
    conversion_rate=df["purchases"] / df["visits"].clip(lower=1),
)
```

分箱：

```python
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 18, 30, 45, 60, float("inf")],
    labels=["未成年", "18-29", "30-44", "45-59", "60+"],
    right=False,
)
```

优先使用列运算和 pandas 内置方法。逐行 `apply(axis=1)` 更慢，也容易隐藏类型和缺失处理问题；只有逻辑难以向量化时再使用。

## 9. 分组聚合：split–apply–combine

```python
summary = (
    df.groupby("city", dropna=False)
      .agg(
          users=("user_id", "nunique"),
          mean_age=("age", "mean"),
          median_income=("income", "median"),
          purchase_rate=("purchased", "mean"),
      )
      .reset_index()
      .sort_values("users", ascending=False)
)
```

流程：

```mermaid
flowchart LR
    SPLIT["按 city 分组"] --> APPLY["每组计数/均值/中位数"] --> COMBINE["合成汇总表"]
```

如果 `purchased` 是 0/1，则均值就是购买率：

$$
\text{mean}(y)=\frac{\sum_i y_i}{N}=\frac{\text{购买人数}}{\text{总人数}}
$$

默认情况下，分组键中的缺失值会被排除；要保留“城市未知”这一组，应显式设置 `dropna=False`。[pandas GroupBy 官方指南](https://pandas.pydata.org/pandas-docs/stable/user_guide/groupby.html)

## 10. 合并表格与连接基数

用户表：

```python
users = pd.DataFrame(
    {
        "user_id": [101, 102, 103],
        "city": ["上海", "北京", "深圳"],
    }
)
```

用户统计表：

```python
features = pd.DataFrame(
    {
        "user_id": [101, 102, 103],
        "visits": [5, 7, 2],
    }
)
```

安全的一对一合并：

```python
merged = users.merge(
    features,
    how="left",
    on="user_id",
    validate="one_to_one",
    indicator=True,
)

print(merged["_merge"].value_counts())
```

`validate` 应表达预期基数：

| 值 | 含义 |
|---|---|
| `one_to_one` | 两边键都唯一 |
| `one_to_many` | 左边唯一，右边可重复 |
| `many_to_one` | 左边可重复，右边唯一 |
| `many_to_many` | 两边均可重复，风险最高 |

> [!danger] 行数爆炸
> 若某键在左表出现 3 次、右表出现 4 次，内连接会产生 $3\times4=12$ 行。合并前检查键的唯一性，合并后检查行数、未匹配比例和 `_merge` 分布。

pandas 的合并行为与 SQL 类似，但双方空键可能彼此匹配，这一点与常见 SQL 行为不同。[pandas `merge` 官方参考](https://pandas.pydata.org/docs/reference/api/pandas.merge.html)

## 11. 从 DataFrame 到模型输入

明确区分标识符、特征和标签：

```python
feature_columns = ["age", "income", "visits"]
target_column = "purchased"

X = df[feature_columns].to_numpy(dtype="float32")
y = df[target_column].to_numpy(dtype="int64")

print(X.shape)  # [N, 3]
print(y.shape)  # [N]
```

不要把以下列直接放进特征：

- 用户 ID 或随机流水号。
- 预测时间之后才产生的字段。
- 标签的变形、人工结论或结果状态。
- 只在训练环境存在、线上无法获得的字段。

类别列仍需编码，数值列通常需要在模型管道中完成缺失填充与缩放；这些会在 [[AI-机器学习从0到1/03-经典机器学习/02-数据划分预处理与数据泄漏|数据划分预处理与数据泄漏]] 中结合 scikit-learn Pipeline 讲解。

## 12. 保存清洗结果

```python
from pathlib import Path

output_path = Path("data/processed/customers_clean.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False, encoding="utf-8")
```

建议保留：

```text
data/raw/          原始数据，只读
data/interim/      中间结果，可重建
data/processed/    最终建模数据，可重建
reports/           数据质量和分析报告
```

原始数据不应被清洗脚本覆盖。清洗结果应能由原始数据和版本化代码重新生成。

## 13. 一个可复用的清洗函数

```python
import pandas as pd


REQUIRED_COLUMNS = {
    "user_id",
    "age",
    "city",
    "income",
    "purchased",
}


def clean_customer_data(df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"缺少列: {sorted(missing_columns)}")

    result = df.copy()

    result["user_id"] = result["user_id"].astype("string").str.strip()
    result["city"] = result["city"].astype("string").str.strip()
    result["age"] = pd.to_numeric(result["age"], errors="coerce")
    result["income"] = pd.to_numeric(result["income"], errors="coerce")
    result["purchased"] = pd.to_numeric(
        result["purchased"], errors="coerce"
    ).astype("Int64")

    result = result.drop_duplicates()
    result = result.loc[result["age"].between(0, 120) | result["age"].isna()]
    result = result.loc[result["income"].ge(0) | result["income"].isna()]

    invalid_targets = ~result["purchased"].isin([0, 1]) & result["purchased"].notna()
    if invalid_targets.any():
        raise ValueError("purchased 只能是 0、1 或缺失")

    return result.reset_index(drop=True)
```

这里选择：

- 缺列时立即失败。
- 不原地修改调用者的数据。
- 非法年龄和收入行被筛出。
- 非法标签直接报错，因为标签定义异常不应被静默修补。

实际项目需要把被排除的数据数量和原因写入质量报告。

## 14. 常见错误

> [!bug] 链式赋值
> `df[df["age"] > 18]["flag"] = 1` 的目标对象不明确。使用 `df.loc[df["age"] > 18, "flag"] = 1`，或显式 `.copy()` 后操作。

> [!bug] 用 `inplace=True` 到处修改
> 连续原地修改让数据来源难追踪。教学和分析代码优先显式赋值给新变量。

> [!bug] 把缺失全部填 0
> 0 可能有真实业务含义。必须先理解缺失机制，再决定删除、填充、增加指示器或交给支持缺失的模型。

> [!bug] 在全量数据上清洗出统计参数
> 中位数、类别词表、异常阈值等若依赖分布，应只从训练集拟合。

> [!bug] 合并后不检查行数
> many-to-many 连接会产生笛卡尔式膨胀。使用 `validate` 和 `indicator`。

> [!bug] 只看 `head()`
> 前几行可能看不出尾部异常、稀有类别、缺失和重复。审计必须包含统计和随机抽样。

## 15. 练习

### 练习 1：审计清单

为一份订单表写出至少 8 个检查项，包括行粒度、主键、时间、金额、标签和重复。

### 练习 2：分组指标

给定 `city`、`user_id`、`revenue`、`purchased`，按城市计算用户数、收入总和、收入中位数和购买率。

> [!question]- 参考答案
> ```python
> result = (
>     df.groupby("city", dropna=False)
>       .agg(
>           users=("user_id", "nunique"),
>           total_revenue=("revenue", "sum"),
>           median_revenue=("revenue", "median"),
>           purchase_rate=("purchased", "mean"),
>       )
>       .reset_index()
> )
> ```

### 练习 3：合并诊断

用户表预期每个 `user_id` 一行，订单汇总表也预期每个用户一行。选择合适的 `validate`，并用 `indicator` 找出没有汇总记录的用户。

> [!question]- 参考答案
> ```python
> merged = users.merge(
>     order_summary,
>     on="user_id",
>     how="left",
>     validate="one_to_one",
>     indicator=True,
> )
> missing = merged.loc[merged["_merge"] == "left_only"]
> ```

## 16. 完成检查

- [ ] 能解释 Series 与 DataFrame 的 Shape 差异。
- [ ] 能按固定流程审计新数据。
- [ ] 能正确处理类型转换、缺失和重复。
- [ ] 能使用 `groupby().agg()` 生成汇总表。
- [ ] 能说明连接基数并用 `validate` 检查。
- [ ] 能把特征和标签转换为正确 Shape 的 NumPy 数组。
- [ ] 能指出至少三种数据泄漏来源。
- [ ] 已完成三个练习。

## 下一课

[[09-数据可视化]]
