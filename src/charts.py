"""四张图。

matplotlib 找不到中文字体时不报错，会直接画方块，所以这里先探测一次再画。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "charts"

CANDIDATES = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC",
              "Source Han Sans SC", "WenQuanYi Micro Hei"]

C1, C2, CG = "#1f4e79", "#c0504d", "#8c8c8c"


def setup_font() -> str:
    """找中文字体，找不到只警告不中断——否则 Linux/CI 上整条流水线会挂掉。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn(
        f"未找到中文字体（试过 {CANDIDATES}），图里的中文会显示成方块。"
        "安装微软雅黑或 SimHei 可解决。"
    )
    return "（无中文字体，中文可能显示为方块）"


def style(ax, title: str, xlabel: str, ylabel: str, source: str = "") -> None:
    """统一排版。

    图注（source）放在整张图底部居中，并给 xlabel 留出 labelpad，
    否则两者会挤在同一行——这是第一版实际踩到的问题。
    """
    ax.set_title(title, fontsize=14, pad=12, loc="left")
    ax.set_xlabel(xlabel, fontsize=10, labelpad=14)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if source:
        ax.figure.text(0.5, 0.008, source, ha="center", fontsize=8, color=CG)


def chart_landscape(ind: pd.DataFrame, path: Path, period: str) -> bool:
    """图 1：全行业营收增速 × 毛利率气泡图。"""
    fig, ax = plt.subplots(figsize=(11, 7))
    x, y = ind["营收增速中位数_pct"], ind["毛利率中位数_pct"]
    ax.scatter(x, y, s=ind["家数"] * 6, alpha=0.55, color=C1,
               edgecolor="white", linewidth=0.8)

    ax.axvline(x.median(), color=CG, lw=1, ls="--")
    ax.axhline(y.median(), color=CG, lw=1, ls="--")
    ax.text(x.max(), y.max(), "  高增长·高毛利", ha="right", va="top", fontsize=9, color=CG)
    ax.text(x.min(), y.min(), "  低增长·低毛利", ha="left", va="bottom", fontsize=9, color=CG)

    marked = set()
    for _, r in pd.concat([ind.nlargest(6, "营收增速中位数_pct"),
                           ind.nlargest(5, "毛利率中位数_pct")]).iterrows():
        if r["industry"] in marked:
            continue
        marked.add(r["industry"])
        # 按所在象限决定偏移方向，避免标签盖住相邻气泡
        dx, dy = (8, 6) if r["毛利率中位数_pct"] >= y.median() else (8, -12)
        ax.annotate(r["industry"], (r["营收增速中位数_pct"], r["毛利率中位数_pct"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=9, color="#333")

    style(ax, "图1  全行业营收增速与毛利率分布", "营收增速中位数（%）", "毛利率中位数（%）",
          f"气泡大小 = 行业公司家数　|　虚线 = 全体中位数　|　数据：东方财富 {period} 业绩报表")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def chart_valuation(ind: pd.DataFrame, path: Path, top_n: int = 10) -> bool:
    """图 2：最便宜 / 最贵的行业（按 PE 历史分位中位数）。"""
    d = ind.dropna(subset=["PE分位中位数_pct"]).copy()
    cheap = d.nsmallest(top_n, "PE分位中位数_pct")
    rich = d.nlargest(top_n, "PE分位中位数_pct")
    plot = pd.concat([cheap, rich]).sort_values("PE分位中位数_pct")

    fig, ax = plt.subplots(figsize=(9, 0.34 * len(plot) + 2.2))
    colors = [C1 if v < 50 else C2 for v in plot["PE分位中位数_pct"]]
    ax.barh(plot["industry"], plot["PE分位中位数_pct"], color=colors, alpha=0.85, height=0.65)
    ax.axvline(50, color=CG, lw=1, ls="--")

    for i, v in enumerate(plot["PE分位中位数_pct"]):
        ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=8.5, color="#444")

    style(ax, f"图2  行业估值温度计：最贵 {top_n} 个 + 最便宜 {top_n} 个（中间省略）",
          "PE(TTM) 历史分位中位数（%）", "",
          "蓝 = 历史偏低位　红 = 历史偏高位　|　亏损公司不参与分位计算　|　数据：百度股市通 + 东方财富")
    ax.set_xlim(0, 108)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def chart_industry_scatter(stk: pd.DataFrame, industry: str, path: Path, period: str) -> bool:
    """图 3：行业内个股 —— 营收增速 × PE 分位。"""
    d = stk.dropna(subset=["PE历史分位_pct", "营收增速_pct"]).copy()
    if len(d) < 3:
        print(f"      [跳过] 有效样本只有 {len(d)} 家，画不出散点")
        return False

    fig, ax = plt.subplots(figsize=(10, 6.5))
    colors = np.where((d["PE历史分位_pct"] < 30) & (d["营收增速_pct"] > 20), "#2e7d32",
             np.where((d["PE历史分位_pct"] > 70) & (d["营收增速_pct"] < 10), C2, C1))
    ax.scatter(d["营收增速_pct"], d["PE历史分位_pct"],
               s=np.clip(d["营收_亿"], 8, 500).astype(float),
               alpha=0.6, c=colors, edgecolor="white", linewidth=0.7)

    ax.axhline(50, color=CG, lw=1, ls="--")
    ax.axvline(20, color=CG, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 8, " 右下：高增且便宜  ", ha="right", fontsize=9, color="#2e7d32")
    ax.text(ax.get_xlim()[0], 95, " 左上：低增却偏贵", ha="left", fontsize=9, color=C2)

    for _, r in d.nlargest(6, "营收_亿").iterrows():
        ax.annotate(r["名称"], (r["营收增速_pct"], r["PE历史分位_pct"]),
                    xytext=(7, 4), textcoords="offset points", fontsize=9, color="#333")

    style(ax, f"图3  {industry}：营收增速与估值分位（{len(d)} 家）",
          "营收同比增速（%）", "PE(TTM) 历史分位（%）",
          f"气泡大小 = 营收规模　|　绿 = 高增且便宜　红 = 低增且偏贵　|　数据：{period} 财报 + 三年 PE 分位")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def chart_distribution(all_df: pd.DataFrame, stk: pd.DataFrame,
                       industry: str, path: Path) -> bool:
    """图 4：选定行业 vs 全市场的 PE 分位分布。"""
    mkt = all_df["pe_pct"].dropna()
    sub = stk["PE历史分位_pct"].dropna()
    if len(sub) < 5:
        print(f"      [跳过] 有效样本只有 {len(sub)} 家，分布图没有意义")
        return False
    bins = np.arange(0, 101, 5)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.hist(mkt, bins=bins, density=True, color=CG, alpha=0.30,
            label=f"全市场（{len(mkt):,} 只）", edgecolor="white", linewidth=0.5)
    ax.hist(sub, bins=bins, density=True, color=C1, alpha=0.60,
            label=f"{industry}（{len(sub)} 只）", edgecolor="white", linewidth=0.5)

    for series, color, ls in [(mkt, CG, ":"), (sub, C1, "--")]:
        med = series.median()
        ax.axvline(med, color=color, lw=1.4, ls=ls)
        ax.text(med, ax.get_ylim()[1] * 0.92, f" 中位数 {med:.0f}%",
                fontsize=8.5, color=color, rotation=90, va="top")

    # 关键读数：低位区间的占比
    low_mkt = (mkt <= 10).mean() * 100
    low_sub = (sub <= 10).mean() * 100
    ax.annotate(f"分位 ≤10%（接近三年最低）：\n全市场 {low_mkt:.0f}%    {industry} {low_sub:.0f}%",
                xy=(0.60, 0.80), xycoords="axes fraction", fontsize=9.5, color="#333",
                bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec=CG, lw=0.6))

    style(ax, f"图4  {industry} 的估值分位落在哪里？", "PE(TTM) 历史分位（%）", "密度",
          "柱高为密度（已按样本量归一），可直接比较形状　|　数据：百度股市通三年 PE 序列")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def main(all_df: pd.DataFrame, ind: pd.DataFrame, stk: pd.DataFrame,
         industry: str, period: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    used = setup_font()
    print(f"      中文字体: {used}")

    jobs = [
        ("图1_全行业增速与毛利率.png", lambda p: chart_landscape(ind, p, period)),
        ("图2_行业估值温度计.png", lambda p: chart_valuation(ind, p)),
        ("图3_行业内增速与估值.png", lambda p: chart_industry_scatter(stk, industry, p, period)),
        ("图4_估值分位分布.png", lambda p: chart_distribution(all_df, stk, industry, p)),
    ]
    for fname, fn in jobs:
        p = OUT / fname
        ok = fn(p)
        if ok:
            print(f"      {fname}")
        else:
            # 关键：跳过时必须删掉上一轮留下的同名图，
            # 否则 README 会引用一张"上次行业"的旧图，看起来像跑成功了
            if p.exists():
                p.unlink()
            print(f"      {fname} 未生成（已删除旧文件）")


if __name__ == "__main__":
    print("请通过 run.py 调用", file=sys.stderr)
