# -*- coding: utf-8 -*-
"""
新闻标题采集管道（长期运行）：11 只 SPDR 行业 ETF + SPY。

设计要点
--------
1. 免费渠道拿不到多年历史标题：yfinance 的 news 只有近期少量标题，
   且本环境里 Yahoo 新闻接口经常不可用。所以本脚本只负责「从今天起攒数据」，
   绝不补造历史新闻。跑得越久，库里的时间跨度越长。
2. 数据源优先级：yfinance 的 Ticker.news -> 失败/为空则用 Google News RSS
   按代码检索兜底（不注册账号、不用 API key）。
3. 情绪词表是内置的简化版 Loughran-McDonald 风格金融词表（正/负各 50 个），
   只做演示级打分，不能替代专业情绪模型。
4. 落库到本目录下的 news.db，主键 (ticker, published_at, title)，
   重复跑不会重复存；每条标题都带采集来源，便于追溯真实性。

运行：.venv/bin/python sentiment/fetch_news.py （在 sentiment/ 目录下运行亦可）
输出：sentiment/news.db，并在终端打印每只标的本次新增条数。
"""

import re
import sqlite3
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

# ---------------- 基本设置 ----------------
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP",
           "XLI", "XLB", "XLU", "XLRE", "XLC"]   # 11 个行业板块
BENCHMARK = "SPY"                                # 基准：标普 500 ETF
DB_PATH = Path(__file__).resolve().parent / "news.db"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
RSS_TEMPLATE = ("https://news.google.com/rss/search?q={q}"
                "&hl=en-US&gl=US&ceid=US:en")
MAX_RETRIES = 4                                  # 网络抖动重试次数
RETRY_SLEEP = 2                                  # 重试间隔（秒）

# ---------------- 简化版 Loughran-McDonald 金融情绪词表 ----------------
# 说明：这是内置的简化版财务情绪词表，参考 Loughran-McDonald（2011）金融语境
# 正/负词表的思路手工挑选，并非完整原版词表，仅用于演示级打分。
# 打分规则：标题里每命中一个正词 +1，每命中一个负词 -1，最后除以命中总词数取平均；
# 没有命中任何词则记 0 分。匹配用单词边界，避免 "gain" 误命中 "against"。
POSITIVE_WORDS = [
    "gain", "gains", "grew", "growth", "rise", "rises", "rising", "rose",
    "strong", "strength", "outperform", "outperforms", "beat", "beats",
    "exceed", "exceeds", "record", "surge", "surges", "surged", "rally",
    "rallies", "boost", "boosts", "boosted", "profit", "profits",
    "profitable", "upbeat", "bullish", "optimistic", "expansion", "expand",
    "expanding", "recovery", "recover", "recovered", "improvement",
    "improve", "improves", "improved", "upgrade", "upgrades", "upgraded",
    "dividend", "dividends", "buyback", "buybacks", "approval", "approved",
    "breakthrough", "milestone", "resilient", "resilience", "solid",
    "healthy", "robust", "favorable", "positive", "upside", "confidence",
]  # 56 个正词（>= 40）

NEGATIVE_WORDS = [
    "loss", "losses", "lose", "losing", "lost", "decline", "declines",
    "declined", "declining", "drop", "drops", "dropped", "fall", "falls",
    "fell", "falling", "weak", "weakness", "slump", "slumps", "slumped",
    "plunge", "plunges", "plunged", "tumble", "tumbles", "tumbled",
    "crash", "crashes", "selloff", "sell-off", "downturn", "downgrade",
    "downgrades", "downgraded", "missed", "misses", "warning", "warnings",
    "warn", "warns", "risk", "risks", "concern", "concerns", "worried",
    "worry", "fear", "fears", "bearish", "pessimistic", "recession",
    "slowdown", "layoff", "layoffs", "lawsuit", "fraud", "probe",
    "investigation", "scandal", "bankruptcy", "default", "defaults",
    "deficit", "lower", "lowered", "shrink", "shrinking", "pressure",
    "pressures", "slashed", "volatile", "volatility", "uncertainty",
    "disappointing", "failed", "failure", "downside", "penalty", "fines",
    "recall", "delays", "delayed", "halt", "halted", "struggles",
    "struggled", "caution", "headwinds",
]  # 80 个负词（>= 40）

# 预编译正则：一次性编译，逐条标题复用
_POS_PATTERNS = [re.compile(r"\b" + re.escape(w) + r"\b", re.I) for w in POSITIVE_WORDS]
_NEG_PATTERNS = [re.compile(r"\b" + re.escape(w) + r"\b", re.I) for w in NEGATIVE_WORDS]


def score_title(title):
    """给单条标题打分：正词+1、负词-1，除以命中词总数取平均；无命中记 0。"""
    pos = sum(len(p.findall(title)) for p in _POS_PATTERNS)
    neg = sum(len(p.findall(title)) for p in _NEG_PATTERNS)
    total = pos + neg
    return round((pos - neg) / total, 4) if total else 0.0


# ---------------- 数据源 1：yfinance Ticker.news ----------------
def fetch_via_yfinance(ticker):
    """优先用 yfinance 的 Ticker.news。接口报错或为空则返回空列表。"""
    try:
        import yfinance as yf
        raw = yf.Ticker(ticker).news or []
    except Exception as exc:                       # Yahoo 限流/接口下线都走兜底
        print(f"    yfinance.news 不可用（{type(exc).__name__}），改用 RSS 兜底")
        return []
    out = []
    for item in raw:
        title = (item.get("title") or "").strip()
        if not title:
            continue
        ts = item.get("providerPublishTime") or item.get("published_at")
        if isinstance(ts, (int, float)):
            published_at = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        elif isinstance(ts, str):
            try:
                published_at = parsedate_to_datetime(ts).astimezone(timezone.utc).isoformat()
            except Exception:
                continue
        else:
            continue
        provider = item.get("provider") or item.get("publisher") or ""
        if isinstance(provider, dict):             # 新版 yfinance 的 provider 是字典
            provider = provider.get("name", "")
        out.append({
            "published_at": published_at,
            "title": title,
            "source": str(provider),
            "via": "yfinance",
        })
    return out


# ---------------- 数据源 2：Google News RSS 兜底 ----------------
def _open_with_retry(url):
    """带重试的 urllib 请求；本环境网络抖动较多，失败时退避重试。"""
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=25) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == MAX_RETRIES - 1:
                print(f"    RSS 抓取失败（{type(exc).__name__}）")
                return None
            time.sleep(RETRY_SLEEP)
    return None


def fetch_via_google_rss(ticker):
    """按代码检索 Google News RSS；用 '<代码> ETF' 消歧，避免 SPY 命中间谍电影。"""
    # 只保留标题里确实出现该代码（可带 $ 前缀）的条目，进一步提高相关性
    code_re = re.compile(r"(?<!\w)\$?" + re.escape(ticker) + r"(?!\w)", re.I)
    query = urllib.parse.quote(f"{ticker} ETF")
    raw = _open_with_retry(RSS_TEMPLATE.format(q=query))
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        print("    RSS 内容解析失败")
        return []
    out = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        pub = item.findtext("pubDate") or ""
        if not title or not pub:
            continue
        if not code_re.search(title):              # 相关性过滤
            continue
        try:
            published_at = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat()
        except Exception:
            continue
        src_el = item.find("source")
        source = (src_el.text or "").strip() if src_el is not None else ""
        # Google News 常在标题末尾拼 " - 来源"，这里去掉后缀避免重复
        if source and title.endswith(" - " + source):
            title = title[: -(len(source) + 3)].strip()
        out.append({
            "published_at": published_at,
            "title": title,
            "source": source,
            "via": "google_news_rss",
        })
    return out


def fetch_headlines(ticker):
    """先试 yfinance，拿不到就用 Google News RSS；返回带来源的标题列表。"""
    items = fetch_via_yfinance(ticker)
    if not items:
        items = fetch_via_google_rss(ticker)
    return items


# ---------------- 落库 ----------------
def init_db(conn):
    """建表：主键去重，重复运行不会重复存同一条标题。"""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS headlines (
            ticker        TEXT NOT NULL,
            published_at  TEXT NOT NULL,
            title         TEXT NOT NULL,
            source        TEXT,
            score         REAL,
            PRIMARY KEY (ticker, published_at, title)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_headlines_ticker_time "
                 "ON headlines(ticker, published_at)")
    conn.commit()


def main():
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)
    print(f"开始采集 {len(SECTORS) + 1} 只标的的近期新闻标题 -> {DB_PATH.name}")
    print("说明：免费渠道只有近期标题，本脚本从今天起积累，不补造历史。\n")

    total_new = 0
    for ticker in SECTORS + [BENCHMARK]:
        items = fetch_headlines(ticker)
        added = 0
        for it in items:
            score = score_title(it["title"])
            cur = conn.execute(
                "INSERT OR IGNORE INTO headlines "
                "(ticker, published_at, title, source, score) VALUES (?, ?, ?, ?, ?)",
                (ticker, it["published_at"], it["title"], it["source"], score),
            )
            added += cur.rowcount                  # 0=已存在，1=新增
        conn.commit()
        via = items[0]["via"] if items else "无数据"
        total_new += added
        print(f"{ticker:5s} 抓取 {len(items):3d} 条 / 本次新增 {added:3d} 条 "
              f"（来源：{via}）")
        if not items:
            print(f"{ticker:5s} 本次未抓到任何标题，如实记为 0 条")

    conn.close()
    print(f"\n完成：本次共新增 {total_new} 条；库内累计 "
          f"{sqlite3.connect(str(DB_PATH)).execute('SELECT COUNT(*) FROM headlines').fetchone()[0]} 条。")


if __name__ == "__main__":
    main()
