---
title: Pandas API 速查表
aliases: [Pandas API速查表]
tags: [AI学习, 附录, Pandas, API, 速查]
status: reference
created: 2026-08-12
---

# Pandas API 速查表

## 读取与检查

```python
df = pd.read_csv(path)
df.head(); df.tail(); df.sample(5)
df.info(); df.describe(include="all")
df.shape; df.columns; df.dtypes
df.isna().mean().sort_values(ascending=False)
df.duplicated().sum()
```

读取时显式指定 dtype、日期、缺失值和编码，避免自动推断改变业务 ID。

## 选择与过滤

```python
df.loc[rows, ["a", "b"]]
df.iloc[:10, :3]
df.query("age >= 18 and city == '上海'")
df.assign(rate=lambda x: x["a"] / x["b"])
```

避免链式赋值；使用 loc 或 assign。

## 聚合与连接

```python
df.groupby("group", as_index=False).agg(
    n=("id", "size"),
    mean_y=("y", "mean")
)
pd.merge(left, right, on="id", how="left", validate="one_to_one")
pd.concat(frames, ignore_index=True)
pd.crosstab(df["y"], df["pred"], normalize="index")
```

merge 后检查行数、未匹配率和 key 唯一性；validate 能抓住意外多对多。

## 时间序列

```python
df["ts"] = pd.to_datetime(df["ts"], utc=True)
df = df.sort_values("ts")
daily = df.set_index("ts").resample("D")["value"].mean()
```

## 输出

```python
df.to_csv(path, index=False)
df.to_parquet(path, index=False)
```

## 机器学习检查

- 标签分布和缺失按 split 比较；
- 聚合特征不能使用预测时点之后数据；
- category 编码映射只从 train 学；
- 拆分后再 fit 预处理；
- 保存 schema、时区和单位。
