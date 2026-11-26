"""
分析：行业横向对比 + 行业内个股估值分位
========================================
两个层次，对应行研的两种日常动作：

  1. 行业层：29 个（可配置门槛）细分行业的中位数指标横向排名
     —— 回答"哪个行业更赚钱、增速更快、估值更贵"
  2. 个股层：在选定行业内部，把增速和估值分位放在一张表里
     —— 回答"这个行业里谁贵谁便宜、贵得有没有道理"

为什么用中位数而不是平均数
--------------------------
行业内的公司规模差异极大（比如半导体里既有千亿龙头也有几十亿的小票），
均值会被尾部拉偏。中位数描述"典型公司"的状态，是行研横向对比的标准做法。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "output"

# 行业样本门槛：低于这个家数的行业，中位数没有统计意义
MIN_STOCKS = 15


def load() -> pd.DataFrame:
    fin = pd.read_csv(DATA / "financials.csv", dtype={"code": str})
    val = pd.read_csv(DATA / "valuation_pe.csv", dtype={"code": str})
    df = fin.merge(val, on="code", how="left")
    # 单位换算：营收/净利润转为亿元，便于阅读
    df["revenue_yi"] = df["revenue"] / 1e8
    df["profit_yi"] = df["net_profit"] / 1e8
    return df


def industry_table(df: pd.DataFrame, min_stocks: int = MIN_STOCKS) -> pd.DataFrame:
    """行业层：各行业的中位数指标 + 覆盖率。"""
    g = df.groupby("industry")
    tbl = pd.DataFrame({
        "家数": g.size(),
        "营收中位数_亿": g["revenue_yi"].median(),
        "净利中位数_亿": g["profit_yi"].median(),
        "营收增速中位数_pct": g["revenue_yoy"].median(),
        "净利增速中位数_pct": g["profit_yoy"].median(),
        "毛利率中位数_pct": g["gross_margin"].median(),
        "ROE中位数_pct": g["roe"].median(),
        "PE中位数": g["pe"].median(),
        # 估值分位：只对有 PE 的公司取中位数，亏损公司不参与
        "PE分位中位数_pct": g["pe_pct"].median(),
        "亏损家数占比_pct": g["pe"].apply(lambda s: (s <= 0).sum() / len(s) * 100),
    }).reset_index()

    tbl = tbl[tbl["家数"] >= min_stocks].copy()
    for c in tbl.columns:
        if c not in ("industry", "家数"):
            tbl[c] = tbl[c].round(1)

    # 给每个指标打行业排名（1 = 最好/最贵，按需解读）
    # 用可空整型 Int64：某些行业中位数可能为 NaN（全部缺失），普通 int 会直接报错
    tbl["营收增速排名"] = tbl["营收增速中位数_pct"].rank(ascending=False, method="min").astype("Int64")
    tbl["毛利率排名"] = tbl["毛利率中位数_pct"].rank(ascending=False, method="min").astype("Int64")
    tbl["PE分位排名"] = tbl["PE分位中位数_pct"].rank(ascending=True, method="min").astype("Int64")
    return tbl.sort_values("营收增速中位数_pct", ascending=False)


def stock_table(df: pd.DataFrame, industry: str) -> pd.DataFrame:
    """个股层：选定行业内部，按营收规模排序的明细。"""
    sub = df[df["industry"] == industry].copy()
    sub = sub.sort_values("revenue_yi", ascending=False)
    cols = ["code", "name", "revenue_yi", "revenue_yoy", "profit_yi", "profit_yoy",
            "gross_margin", "roe", "eps", "pe", "pe_pct", "pe_median"]
    out = sub[cols].rename(columns={
        "code": "代码", "name": "名称", "revenue_yi": "营收_亿",
        "revenue_yoy": "营收增速_pct", "profit_yi": "净利_亿",
        "profit_yoy": "净利增速_pct", "gross_margin": "毛利率_pct",
        "roe": "ROE_pct", "pe": "PE_TTM", "pe_pct": "PE历史分位_pct",
        "pe_median": "PE三年中位数",
    })
    out = out.round(1)
    # 增速 vs 分位：判断"贵不贵"和"值不值"是否匹配
    out["估值与增速"] = np.where(
        (out["PE历史分位_pct"] > 70) & (out["营收增速_pct"] < 10), "贵且不涨",
        np.where((out["PE历史分位_pct"] < 30) & (out["营收增速_pct"] > 20), "便宜且高增",
                 np.where(out["PE历史分位_pct"].isna(), "PE失效(亏损)", "中性")))
    return out


def main(industry: str = "医疗器械") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    print(f"数据: {len(df):,} 家公司, {df['industry'].nunique()} 个细分行业")

    ind = industry_table(df)
    ind.to_csv(OUT / "行业横向对比.csv", index=False, encoding="utf-8-sig")
    print(f"行业层: {len(ind)} 个行业(成分>={MIN_STOCKS}) -> output/行业横向对比.csv")

    top = ind.head(5)[["industry", "家数", "营收增速中位数_pct", "毛利率中位数_pct", "PE分位中位数_pct"]]
    print("\n营收增速最快的 5 个行业:")
    print(top.to_string(index=False))

    if industry not in set(df["industry"]):
        print(f"\n[注意] 行业 '{industry}' 不在数据里，跳过个股层")
        return
    stk = stock_table(df, industry)
    stk.to_csv(OUT / f"个股对比_{industry}.csv", index=False, encoding="utf-8-sig")
    print(f"\n个股层: {industry} {len(stk)} 只 -> output/个股对比_{industry}.csv")
    print(stk.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
