"""行业层和个股层两张表。

用中位数不用平均数：同一个行业里公司规模差几十倍，均值会被尾部拉偏。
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
# 估值统计的独立门槛：有效 PE 分位不足这个数时，PE 相关列置空
MIN_VALID_PE = 10


def load(report_date: str | None = None) -> pd.DataFrame:
    fin = pd.read_csv(DATA / "financials.csv", dtype={"code": str})
    val_file = (DATA / f"valuation_pe_{report_date}.csv") if report_date else None
    if val_file is None or not val_file.exists():
        cands = sorted(DATA.glob("valuation_pe_*.csv"))
        if not cands:
            raise FileNotFoundError("找不到估值缓存，请先运行 --fetch")
        val_file = cands[-1]
    print(f"      估值数据: {val_file.name}")
    val = pd.read_csv(val_file, dtype={"code": str})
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
        "有效PE家数": g["pe_pct"].count(),
        "营收中位数_亿": g["revenue_yi"].median(),
        "净利中位数_亿": g["profit_yi"].median(),
        "营收增速中位数_pct": g["revenue_yoy"].median(),
        "净利增速中位数_pct": g["profit_yoy"].median(),
        "毛利率中位数_pct": g["gross_margin"].median(),
        "ROE中位数_pct": g["roe"].median(),
        # 只用正 PE 取中位数：亏损股的负 PE 会把行业中位数拉到 0 以下，没有解释意义
        "PE中位数": g["pe"].apply(lambda s: s[s > 0].median()),
        # 估值分位：只对有 PE 的公司取中位数，亏损公司不参与
        "PE分位中位数_pct": g["pe_pct"].median(),
        # 分母只算有 PE 的公司，否则缺失值会被当成"非亏损"，系统性低估
        "亏损家数占比_pct": g["pe"].apply(lambda s: (s <= 0).sum() / s.notna().sum() * 100),
    }).reset_index()

    tbl = tbl[tbl["家数"] >= min_stocks].copy()
    # 估值相关的统计另设门槛：成分股够多不代表有效 PE 够多，
    # 例如影视院线 18 家公司只有 4 个有效分位，这种"行业估值中位数"没有意义
    thin = tbl["有效PE家数"] < MIN_VALID_PE
    tbl.loc[thin, ["PE中位数", "PE分位中位数_pct"]] = float("nan")
    for c in tbl.columns:
        if c not in ("industry", "家数"):
            tbl[c] = tbl[c].round(1)

    # 给每个指标打行业排名（1 = 最好/最贵，按需解读）
    # 用可空整型 Int64：某些行业中位数可能为 NaN（全部缺失），普通 int 会直接报错
    # 三个排名方向不同，看的时候注意：
    #   营收增速排名 1 = 增速最高（降序）
    #   毛利率排名   1 = 毛利率最高（降序）
    #   PE分位排名   1 = 估值最便宜（升序）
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
    out["估值与增速"] = np.select(
        [
            out["PE历史分位_pct"].isna() & out["PE_TTM"].isna(),
            out["PE历史分位_pct"].isna() & (out["PE_TTM"] <= 0),
            out["PE历史分位_pct"].isna(),
            (out["PE历史分位_pct"] > 70) & (out["营收增速_pct"] < 10),
            (out["PE历史分位_pct"] < 30) & (out["营收增速_pct"] > 20),
        ],
        ["无估值数据", "PE失效(亏损)", "正PE历史不足", "贵且不涨", "便宜且高增"],
        default="中性")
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
