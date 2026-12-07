# Financial News Sentiment Pipeline

金融新闻标题采集 + 词典法情绪打分 + 与价格混合回测的管道演示。

## 管道

fetch_news.py 采集财经新闻标题（本次样本 416 条真实标题）→ 词典法打情绪分（非 LLM 打分）→ sentiment_backtest.py 把情绪因子与价格数据对齐做混合回测。

## 样本说明

真实连续覆盖仅 2026 年 4 月至 11 月共 8 个月，样本不足。本仓库只展示采集与回测管道的工程实现，不作因子有效性结论。结果记录见 sentiment_results.md。

## 文件

- fetch_news.py — 新闻采集
- sentiment_backtest.py — 情绪打分与混合回测
- sentiment_results.md — 运行结果记录

本项目为个人研究项目，开发过程有 AI 工具协作，管道与结论由本人核验。
