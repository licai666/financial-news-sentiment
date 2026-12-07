# -*- coding: utf-8 -*-
"""
新闻情绪因子回测：纯动量 vs 动量+情绪 vs SPY。

严格遵守的事实约束
------------------
1. 只用 news.db 里真实采集到的新闻；不补造历史标题。
2. 新闻覆盖窗口由数据自动识别：取「最近一段连续、每月至少有 MIN_COVERED
   个板块有标题」的月份区间。散落在 2010~2025 的零星旧标题不构成连续覆盖，
   不纳入回测（否则会把 8 个月的样本伪装成 16 年回测）。
3. 三条线都只在这个真实窗口内计算指标，窗口外一律不算。

规则
----
- 动量：过去 126 个交易日涨幅（约 6 个月），月末调仓（与根目录回测一致）。
- 情绪：当月至调仓日为止、该板块所有标题 score 的均值。
- 混合：动量排名与情绪排名各占 50%（先各自转成 0~1 分位再平均），选前 3 等权。
- 成本：按换手收 0.05%/边（与根目录回测一致）。

运行：.venv/bin/python sentiment_backtest.py
输出：终端打印指标对比 + 一段 ===RESULT_JSON=== ... ===END=== 的真实结果数据，
     供写入 sentiment_results.md。
"""

import io
import json
import sqlite3
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- 基本设置（与根目录回测保持一致） ----------------
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP",
           "XLI", "XLB", "XLU", "XLRE", "XLC"]   # 11 个行业板块
BENCHMARK = "SPY"
START = "2014-06-01"                             # 多下一年，给动量窗口留预热期
LOOKBACK = 126                                   # 动量窗口：约 6 个月交易日
TOP_N = 3                                        # 每期持有前 3 名
COST_RATE = 0.0005                               # 单边交易成本 0.05%
MIN_COVERED = 5                                  # 一个月至少 5 个板块有标题才算「被覆盖」
DB_PATH = Path(__file__).resolve().parent / "news.db"


# ---------------- 第一步：价格（照根目录脚本的办法） ----------------
def load_prices():
    """优先 yfinance 逐只下载复权收盘价（带重试）；缺数据再用 Stooq 免费 CSV 补。"""
    tickers = SECTORS + [BENCHMARK]
    frames = {}
    try:
        import yfinance as yf
        for t in tickers:
            for attempt in range(3):
                try:
                    d = yf.download(t, start=START, auto_adjust=True, progress=False)
                    if not d.empty:
                        frames[t] = d["Close"].squeeze()
                        break
                except Exception as exc:
                    print(f"  {t} 第 {attempt + 1} 次下载失败（{type(exc).__name__}）")
                time.sleep(5)
    except Exception as exc:
        print(f"yfinance 整体出错（{exc}）")
    missing = [t for t in tickers if t not in frames]
    print(f"价格下载：yfinance 成功 {len(frames)}/{len(tickers)} 只")
    if not missing:
        return pd.DataFrame(frames)
    # 兜底：Stooq 免费日线 CSV（注意：Stooq 是未复权价）
    print(f"yfinance 缺 {missing}，改用 Stooq 免费 CSV 补齐")
    for t in missing:
        url = f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d"
        for attempt in range(3):
            try:
                raw = urllib.request.urlopen(url, timeout=30).read().decode()
                d = pd.read_csv(io.StringIO(raw), parse_dates=["Date"])
                frames[t] = d.set_index("Date")["Close"]
                break
            except Exception as exc:
                print(f"  Stooq {t} 第 {attempt + 1} 次失败（{type(exc).__name__}）")
                time.sleep(3)
    return pd.DataFrame(frames)


# ---------------- 第二步：新闻与覆盖窗口 ----------------
def load_headlines():
    """从 news.db 读出所有真实标题，附上日期与月份字段。"""
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT ticker, published_at, title, source, score FROM headlines"
    ).fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=["ticker", "published_at", "title", "source", "score"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["published_at"].str[:10]).dt.date
    df["month"] = df["published_at"].str[:7]
    return df


def _month_index(s):
    y, m = (int(x) for x in s.split("-"))
    return y * 12 + m - 1


def detect_coverage(headlines):
    """
    自动识别真实覆盖窗口：最近一段连续月份，且每月至少有 MIN_COVERED 个板块有标题。
    返回 (start_ts, end_ts, start_month, end_month, months)。
    """
    if headlines.empty:
        raise RuntimeError("news.db 里没有新闻，无法回测")
    counts = headlines.groupby(["month", "ticker"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SECTORS, fill_value=0)
    covered = [m for m in sorted(counts.index)
               if int((counts.loc[m, SECTORS] >= 1).sum()) >= MIN_COVERED]
    if not covered:
        raise RuntimeError(f"没有任何月份达到 {MIN_COVERED} 个板块的覆盖门槛")
    # 切成连续段，取最近（最后）一段
    runs, cur, prev = [], [], None
    for m in covered:
        if prev is not None and _month_index(m) != _month_index(prev) + 1:
            runs.append(cur)
            cur = []
        cur.append(m)
        prev = m
    runs.append(cur)
    last_run = runs[-1]
    start_month, end_month = last_run[0], last_run[-1]
    start_ts = pd.Timestamp(start_month + "-01")
    end_ts = pd.Timestamp(end_month + "-01") + pd.offsets.MonthEnd(0)
    return start_ts, end_ts, start_month, end_month, len(last_run)


def sentiment_asof(headlines, day):
    """截至调仓日当天，取当月各板块标题 score 的均值（避免用到未来标题）。"""
    sub = headlines[headlines["date"] <= day.date()]
    g = sub.groupby(["month", "ticker"])["score"].mean()
    key = day.strftime("%Y-%m")
    return {t: float(v) for (m, t), v in g.items() if m == key}


# ---------------- 第三步：调仓计划 ----------------
def build_schedule(prices, momentum, headlines, start_ts, end_ts, with_sentiment):
    """
    月末调仓：每个月末交易日选前 TOP_N 名。
    with_sentiment=False -> 纯动量；True -> 动量/情绪排名各 50% 混合。
    """
    window = prices.loc[start_ts:end_ts]
    if window.empty:
        return {}
    month_ends = window.resample("ME").last().index
    schedule = {}
    for me in month_ends:
        pos = prices.index.searchsorted(me, side="right") - 1
        if pos < 0:
            continue
        day = prices.index[pos]
        if not (start_ts <= day <= end_ts):
            continue
        mom = momentum.loc[day].dropna()           # 历史不足 126 天的板块自动缺席
        if len(mom) < TOP_N:
            continue
        if with_sentiment:
            sent = sentiment_asof(headlines, day)
            # 混合策略只考虑「动量+情绪都有数据」的板块
            universe = [t for t in mom.index if t in sent]
            if len(universe) < MIN_COVERED:
                continue
            mom_rank = mom[universe].rank()        # 名次：越高越好
            sent_rank = pd.Series({t: sent[t] for t in universe}).rank()
            n = len(universe)
            mom_pct = (mom_rank - 1) / (n - 1) if n > 1 else mom_rank * 0
            sent_pct = (sent_rank - 1) / (n - 1) if n > 1 else sent_rank * 0
            blend = 0.5 * mom_pct + 0.5 * sent_pct
            picked = blend.nlargest(TOP_N).index.tolist()
        else:
            picked = mom.nlargest(TOP_N).index.tolist()
        schedule[day] = picked
    return schedule


# ---------------- 第四步：逐日模拟净值 ----------------
def run_backtest(prices, schedule, start, end):
    """与根目录脚本同款：调仓日扣换手成本，随后按持仓日收益推进净值。"""
    dates = prices.index[(prices.index >= start) & (prices.index <= end)]
    if len(dates) < 2 or not schedule:
        return pd.Series(dtype=float, name="策略")
    prev = [d for d in sorted(schedule) if d <= start]
    weights = {t: 1.0 / TOP_N for t in schedule[prev[-1]]} if prev else {}
    daily_ret = prices.pct_change()
    nav, series = 1.0, {}
    for day in dates:
        if day in schedule:
            new_w = {t: 1.0 / TOP_N for t in schedule[day]}
            names = set(weights) | set(new_w)
            turnover = sum(abs(new_w.get(t, 0) - weights.get(t, 0)) for t in names)
            nav *= (1 - turnover * COST_RATE)
            weights = new_w
        r = sum(w * daily_ret.at[day, t] for t, w in weights.items()
                if pd.notna(daily_ret.at[day, t]))
        nav *= (1 + r)
        series[day] = nav
    return pd.Series(series, name="策略")


# ---------------- 第五步：指标（与根目录脚本同款公式） ----------------
def calc_metrics(nav):
    if len(nav) < 2:
        return {"年化收益": float("nan"), "最大回撤": float("nan"),
                "夏普比率": float("nan"), "期末净值": float("nan"),
                "累计收益": float("nan")}
    ret = nav.pct_change().dropna()
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    ann_ret = nav.iloc[-1] ** (1 / years) - 1
    ann_vol = ret.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")
    max_dd = (nav / nav.cummax() - 1).min()
    return {"年化收益": ann_ret, "最大回撤": max_dd, "夏普比率": sharpe,
            "期末净值": nav.iloc[-1], "累计收益": nav.iloc[-1] - 1}


def main():
    headlines = load_headlines()
    counts = (headlines.groupby("ticker").size().reindex(SECTORS + [BENCHMARK], fill_value=0)
              if not headlines.empty else pd.Series(0, index=SECTORS + [BENCHMARK]))
    start_ts, end_ts, start_month, end_month, n_months = detect_coverage(headlines)
    print(f"真实新闻覆盖窗口：{start_month} ~ {end_month}（{n_months} 个连续月）")
    print(f"全部标题时间跨度：{headlines.published_at.min()[:10]} ~ "
          f"{headlines.published_at.max()[:10]}（共 {len(headlines)} 条）")
    print("注：窗口外的零星旧标题不构成连续覆盖，不纳入本次回测。")

    prices = load_prices().dropna(how="all")
    prices = prices[prices[BENCHMARK].notna()]     # 以 SPY 交易日为准
    momentum = prices[SECTORS].pct_change(LOOKBACK)

    sched_pure = build_schedule(prices, momentum, headlines, start_ts, end_ts, False)
    sched_blend = build_schedule(prices, momentum, headlines, start_ts, end_ts, True)
    print(f"调仓次数：纯动量 {len(sched_pure)} 次 / 动量+情绪 {len(sched_blend)} 次")
    if not sched_pure or not sched_blend:
        raise RuntimeError("覆盖窗口内调仓次数不足，无法回测")

    # 两条策略线对齐到同一评估起点，保证可比
    eval_start = max(min(sched_pure), min(sched_blend))
    nav_pure = run_backtest(prices, sched_pure, eval_start, end_ts)
    nav_blend = run_backtest(prices, sched_blend, eval_start, end_ts)
    common = nav_pure.index.intersection(nav_blend.index)
    nav_pure, nav_blend = nav_pure.reindex(common), nav_blend.reindex(common)
    # 归一化到同一起点（起点即首次调仓日附近）
    nav_pure = nav_pure / nav_pure.iloc[0]
    nav_blend = nav_blend / nav_blend.iloc[0]
    bench = prices[BENCHMARK].reindex(nav_pure.index)
    nav_spy = (bench / bench.iloc[0]).rename("SPY")

    m_pure = calc_metrics(nav_pure)
    m_blend = calc_metrics(nav_blend)
    m_spy = calc_metrics(nav_spy)
    table = pd.DataFrame({"纯动量": m_pure, "动量+情绪": m_blend, "SPY买入持有": m_spy})
    print(f"\n评估区间：{nav_pure.index[0].date()} ~ {nav_pure.index[-1].date()}"
          f"（{len(nav_pure)} 个交易日）")
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))

    # 真实结果数据（供 sentiment_results.md 引用，避免手抄出错）
    result = {
        "coverage": {
            "start_month": start_month, "end_month": end_month,
            "contiguous_months": n_months,
            "first_headline": headlines.published_at.min(),
            "last_headline": headlines.published_at.max(),
            "eval_start": str(nav_pure.index[0].date()),
            "eval_end": str(nav_pure.index[-1].date()),
            "trading_days": len(nav_pure),
            "rebalances_pure": len(sched_pure),
            "rebalances_blend": len(sched_blend),
            "min_covered_sectors": MIN_COVERED,
        },
        "headline_counts": {t: int(counts[t]) for t in SECTORS + [BENCHMARK]},
        "metrics": {"纯动量": m_pure, "动量+情绪": m_blend, "SPY买入持有": m_spy},
    }
    print("\n===RESULT_JSON===")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print("===END===")


if __name__ == "__main__":
    main()
