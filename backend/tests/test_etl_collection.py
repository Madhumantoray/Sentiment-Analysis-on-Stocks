"""Tests for the collection scripts and the daily pipeline orchestrator.

Network access and FinBERT are replaced with fakes, so these cover the
plumbing that actually runs on a schedule: fetch, dedupe, score, store.
"""

from datetime import date

import pandas as pd
import pytest

from database.database import get_db
from database.models import NewsSentiment, StockPrice
from scripts import build_research_dataset, collect_news, collect_stock_data, run_daily_pipeline

HEADLINES = [
    {"headline": "Reliance Q2 profit rises - Moneycontrol", "published_date": "2026-12-09T04:30:00+00:00"},
    {"headline": "Reliance wins new order - Economic Times", "published_date": "2026-12-09T05:30:00+00:00"},
]


@pytest.fixture
def fake_news(monkeypatch):
    monkeypatch.setattr(
        collect_news, "fetch_news_headlines", lambda symbol: [dict(a) for a in HEADLINES]
    )
    monkeypatch.setattr(collect_news, "_fetch_yfinance_news", lambda symbol: [])

    def fake_analyze(articles):
        return [
            {
                "headline": article["headline"],
                "published_date": article["published_date"],
                "label": "positive",
                "confidence": 0.9,
                "sentiment_score": 0.9,
            }
            for article in articles
        ]

    monkeypatch.setattr(collect_news, "analyze_sentiment", fake_analyze)


def test_collect_for_symbol_scores_and_stores_headlines(fake_news):
    stats = collect_news.collect_for_symbol("RELIANCE.NS")

    assert stats["google_news"] == 2
    assert stats["after_dedup"] == 2
    assert stats["scored"] == 2
    assert stats["inserted"] == 2
    assert stats["skipped"] == 0
    assert stats["errors"] == 0

    with get_db() as db:
        rows = db.query(NewsSentiment).all()

    assert {row.cleaned_headline for row in rows} == {
        "Reliance Q2 profit rises",
        "Reliance wins new order",
    }
    assert all(row.sentiment_label == "positive" for row in rows)


def test_collect_for_symbol_is_idempotent(fake_news):
    collect_news.collect_for_symbol("RELIANCE.NS")
    second = collect_news.collect_for_symbol("RELIANCE.NS")

    assert second["inserted"] == 0
    assert second["skipped"] == 2

    with get_db() as db:
        assert db.query(NewsSentiment).count() == 2


def test_collect_for_symbol_survives_a_news_source_failure(monkeypatch):
    def boom(symbol):
        raise RuntimeError("Google News is down")

    monkeypatch.setattr(collect_news, "fetch_news_headlines", boom)
    monkeypatch.setattr(collect_news, "_fetch_yfinance_news", lambda symbol: [])

    stats = collect_news.collect_for_symbol("RELIANCE.NS")

    assert stats["errors"] == 1
    assert stats["inserted"] == 0


def _price_frame():
    return pd.DataFrame(
        [
            {
                "date": date(2026, 12, 9),
                "open": 1500.0,
                "high": 1520.0,
                "low": 1490.0,
                "close": 1510.0,
                "volume": 1000,
                "rsi": 55.0,
                "macd": 1.0,
                "macd_signal": 0.8,
                "macd_histogram": 0.2,
            }
        ]
    )


def test_collect_stock_data_stores_prices(monkeypatch):
    monkeypatch.setattr(collect_stock_data, "download_prices", lambda symbol: _price_frame())

    stats = collect_stock_data.collect_for_symbol("RELIANCE.NS")

    assert stats == {"symbol": "RELIANCE.NS", "rows": 1, "inserted": 1, "skipped": 0}

    with get_db() as db:
        assert db.query(StockPrice).count() == 1


def test_collect_stock_data_handles_an_empty_download(monkeypatch):
    monkeypatch.setattr(collect_stock_data, "download_prices", lambda symbol: pd.DataFrame())

    stats = collect_stock_data.collect_for_symbol("RELIANCE.NS")

    assert stats == {"symbol": "RELIANCE.NS", "rows": 0, "inserted": 0, "skipped": 0}


def test_pipeline_runs_all_three_steps(monkeypatch):
    monkeypatch.setattr(
        collect_news,
        "collect_all",
        lambda: [{"symbol": "RELIANCE.NS", "inserted": 2, "errors": 0}],
    )
    monkeypatch.setattr(
        collect_stock_data,
        "collect_all",
        lambda: [{"symbol": "RELIANCE.NS", "rows": 5, "inserted": 5, "skipped": 0}],
    )
    monkeypatch.setattr(
        build_research_dataset,
        "build_all",
        lambda: [{"symbol": "RELIANCE.NS", "sentiment_dates": 1, "inserted": 1, "updated": 0}],
    )

    summary = run_daily_pipeline.run_pipeline()

    assert summary["success"] is True
    assert summary["news_collection"]["total_inserted"] == 2
    assert summary["stock_collection"]["total_inserted"] == 5
    assert summary["research_build"]["total_inserted"] == 1


def test_pipeline_reports_a_failed_step_without_stopping(monkeypatch):
    def boom():
        raise RuntimeError("collector exploded")

    monkeypatch.setattr(collect_news, "collect_all", boom)
    monkeypatch.setattr(
        collect_stock_data,
        "collect_all",
        lambda: [{"symbol": "RELIANCE.NS", "rows": 1, "inserted": 1, "skipped": 0}],
    )
    monkeypatch.setattr(build_research_dataset, "build_all", lambda: [])

    summary = run_daily_pipeline.run_pipeline()

    assert summary["success"] is False
    assert summary["news_collection"] == {"error": "collector exploded"}
    assert summary["stock_collection"]["total_inserted"] == 1
