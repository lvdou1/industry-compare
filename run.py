"""
一键：取数 → 行业对比 → 出图

用法:
    python run.py                      # 默认行业：医疗器械
    python run.py -i 半导体            # 换一个行业
    python run.py --no-fetch           # 跳过取数，用已有数据（改分析逻辑时用）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import analyze
import charts
import fetch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--industry", default="医疗器械", help="要深挖的细分行业")
    # 默认离线：仓库自带数据，没网也能跑。要更新到新季度才加 --fetch
    ap.add_argument("--fetch", action="store_true", help="联网重新取数（默认用仓库自带数据）")
    args = ap.parse_args()

    # 输出目录可能被清掉，先确保存在，否则 to_csv 会直接抛 OSError
    (ROOT / "output").mkdir(parents=True, exist_ok=True)

    if args.fetch:
        fetch.main()

    print("\n=== 分析 ===")
    df = analyze.load(fetch.REPORT_DATE)
    ind = analyze.industry_table(df)
    ind.to_csv(ROOT / "output" / "行业横向对比.csv", index=False, encoding="utf-8-sig")
    print(f"行业层: {len(ind)} 个行业 -> output/行业横向对比.csv")
    print(ind.head(5)[["industry", "家数", "营收增速中位数_pct",
                       "毛利率中位数_pct", "PE分位中位数_pct"]].to_string(index=False))

    if args.industry not in set(df["industry"]):
        print(f"\n[跳过] 行业 '{args.industry}' 不在数据里")
        return 0
    stk = analyze.stock_table(df, args.industry)
    stk.to_csv(ROOT / "output" / f"个股对比_{args.industry}.csv",
               index=False, encoding="utf-8-sig")
    print(f"\n个股层: {args.industry} {len(stk)} 只 -> output/个股对比_{args.industry}.csv")
    print(stk.head(8).to_string(index=False))

    print("\n=== 出图 ===")
    # 图注用报告期，改了 REPORT_DATE 图注会跟着变
    rd = fetch.REPORT_DATE
    period = f"{rd[:4]}Q{(int(rd[4:6]) + 2) // 3}"
    charts.main(df, ind, stk, args.industry, period)
    return 0


if __name__ == "__main__":
    sys.exit(main())
