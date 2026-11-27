"""取数：全市场财报 + 个股估值分位。

财报走东财业绩报表，一次能拿全市场；估值只能逐只查百度，5,800 只 8 并发大约 7 分钟。
逐只拉容易中断，所以每 100 只落一次盘，重跑会跳过已取过的。
"""

from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

REPORT_DATE = "20260930"      # 财务报告期，改成最新季度
MAX_WORKERS = 8
RETRIES = 2

# 东财业绩报表 → 英文列名
FIN_COLMAP = {
    "股票代码": "code",
    "股票简称": "name",
    "每股收益": "eps",
    "营业总收入-营业总收入": "revenue",
    "营业总收入-同比增长": "revenue_yoy",
    "净利润-净利润": "net_profit",
    "净利润-同比增长": "profit_yoy",
    "每股净资产": "bps",
    "净资产收益率": "roe",
    "每股经营现金流量": "ocf_ps",
    "销售毛利率": "gross_margin",
    "所处行业": "industry",
    "最新公告日期": "announce_date",
}


def fetch_financials(report_date: str = REPORT_DATE) -> pd.DataFrame:
    """一次拉全市场某报告期的业绩报表。"""
    print(f"[1/2] 拉取 {report_date} 全市场业绩报表 ...")
    raw = ak.stock_yjbb_em(date=report_date)
    df = raw[list(FIN_COLMAP)].rename(columns=FIN_COLMAP)
    df["code"] = df["code"].astype(str).str.zfill(6)
    for c in ["eps", "revenue", "revenue_yoy", "net_profit", "profit_yoy",
              "bps", "roe", "ocf_ps", "gross_margin"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates("code").sort_values("code")

    out = DATA / "financials.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"      {len(df):,} 家公司, {df['industry'].nunique()} 个细分行业 -> {out.name}")
    return df


def percentile_of_latest(series: pd.Series, window_days: int | None = None) -> dict:
    """当前值在历史序列中的分位。

    分位 = 历史中低于当前值的天数占比。10% 表示比过去 90% 的时间都便宜。
    PE <= 0（亏损）不参与分位计算，直接返回 NaN —— 否则负 PE 会把分位算成"极便宜"。
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if window_days:
        s = s.tail(window_days)
    # 分位只能用正 PE 算，所以要求「正 PE 的天数」够，而不是总记录数够——
    # 否则一家三年只盈利过几天的公司也会算出极端分位
    pos = s[s > 0]
    if len(pos) < 60:
        return {"pe": float(s.iloc[-1]) if len(s) else None, "pe_pct": None,
                "pe_median": None, "pe_days": len(pos)}
    latest = float(s.iloc[-1])
    med = round(float(pos.median()), 2) if len(pos) else None
    if latest <= 0:
        return {"pe": latest, "pe_pct": None, "pe_median": med, "pe_days": len(s)}
    return {
        "pe": latest,
        "pe_pct": round(float((pos < latest).mean() * 100), 1),
        "pe_median": med,
        "pe_days": len(s),
    }


def fetch_one_valuation(code: str, period: str = "近三年") -> dict:
    """单只股票的 PE(TTM) 历史分位。失败返回 None 字段，由上层过滤。"""
    for attempt in range(RETRIES + 1):
        try:
            df = ak.stock_zh_valuation_baidu(symbol=code, indicator="市盈率(TTM)", period=period)
            if df is None or df.empty:
                return {"code": code}
            r = percentile_of_latest(df["value"])
            return {"code": code, **r}
        except Exception:
            if attempt < RETRIES:
                time.sleep(0.8 * (attempt + 1))
    return {"code": code}


def valuation_path(report_date: str = REPORT_DATE) -> Path:
    """估值缓存按报告期分文件。

    财报按季度更新，估值序列是"截至今天"的三年日频。如果两者共用一个缓存文件，
    改了 REPORT_DATE 重跑会出现「新季度财报 + 旧日期估值」的静默混用。
    """
    return DATA / f"valuation_pe_{report_date}.csv"


def fetch_valuations(codes: list[str], period: str = "近三年",
                     report_date: str = REPORT_DATE) -> pd.DataFrame:
    """并发拉估值分位，增量落盘、支持断点续跑。"""
    out = valuation_path(report_date)
    done: set[str] = set()
    if out.exists():
        old = pd.read_csv(out, dtype={"code": str})
        done = set(old["code"])
        print(f"[2/2] 已有 {len(done):,} 只，续跑剩余 {len(codes) - len(done):,} 只")
    else:
        print(f"[2/2] 拉取 {len(codes):,} 只的 PE 历史分位（约 6-9 分钟）...")

    todo = [c for c in codes if c not in done]
    if not todo:
        print("      估值数据已完整")
        return pd.read_csv(out, dtype={"code": str})

    rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(fetch_one_valuation, c, period): c for c in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            r["as_of"] = dt.date.today().isoformat()   # 记录抓取日期，输出里能看到
            rows.append(r)
            if len(rows) % 100 == 0 or i == len(todo):
                # 只落盘成功的记录；失败的（pe 为空）不写，下次运行会重试
                batch = pd.DataFrame([r for r in rows if r.get("pe") is not None])
                header = not out.exists()
                batch.to_csv(out, mode="a", header=header, index=False, encoding="utf-8-sig")
                rows = []
            el = time.time() - t0
            print(f"      {i:4}/{len(todo)}  已用 {el:5.0f}s  "
                  f"ETA {el / i * (len(todo) - i):4.0f}s", end="\r")
    print()

    return pd.read_csv(out, dtype={"code": str})


def main(scopes: str = "all") -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    fin = fetch_financials()
    val = fetch_valuations(fin["code"].tolist(), report_date=REPORT_DATE)
    ok = val["pe_pct"].notna().sum()
    print(f"\n完成：财报 {len(fin):,} 家，估值分位有效 {ok:,} 只"
          f"（{ok / len(fin) * 100:.0f}%，其余为亏损或上市不足）")


if __name__ == "__main__":
    main()
