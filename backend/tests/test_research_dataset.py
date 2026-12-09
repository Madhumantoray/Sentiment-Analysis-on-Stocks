"""Tests for the research dataset builder (the ETL step after collection)."""

from datetime import date, datetime

import pytest

from database.database import get_db
from database.models import NewsSentiment, ResearchMetric, StockPrice
from scripts.build_research_dataset import (
    build_for_symbol,
    load_prices_as_df,
    load_sentiment_dates,
    store_research_metrics,
)

TRADING_DAYS = [
    date(2026, 12, 7),
    date(2026, 12, 8),
    date(2026, 12, 9),
    date(2026, 12, 10),
    date(2026, 12, 11),
]
STOCK_CLOSES = [100.0, 101.0, 99.0, 105.0, 110.0]
BENCHMARK_CLOSES = [200.0, 200.0, 200.0, 202.0, 204.0]


def _add_news(db, published_at: datetime, score: float, headline: str):
    db.add(
        NewsSentiment(
            symbol="RELIANCE.NS",
            headline=headline,
            source="google_news_rss",
            published_at=published_at,
            sentiment_label="positive" if score > 0 else "negative",
            sentiment_confidence=abs(score),
            sentiment_score=score,
        )
    )


def _add_prices(db, symbol: str, closes):
    for trading_day, close in zip(TRADING_DAYS, closes):
        db.add(StockPrice(symbol=symbol, date=trading_day, close=close))


def test_load_sentiment_dates_averages_by_trading_day(db):
    # 04:30 UTC is 10:00 IST (before the close); 11:00 UTC is 16:30 IST (after).
    _add_news(db, datetime(2026, 12, 9, 4, 30), 0.4, "Headline A")
    _add_news(db, datetime(2026, 12, 9, 5, 30), 0.2, "Headline B")
    _add_news(db, datetime(2026, 12, 9, 11, 0), -0.2, "Headline C")
    db.commit()

    sentiment_dates = load_sentiment_dates(db, "RELIANCE.NS")

    assert sentiment_dates == [
        (date(2026, 12, 9), 0.3),
        (date(2026, 12, 10), -0.2),
    ]


def test_load_sentiment_dates_skips_unscored_headlines(db):
    _add_news(db, datetime(2026, 12, 9, 4, 30), 0.0, "Neutral headline")
    db.add(
        NewsSentiment(
            symbol="RELIANCE.NS",
            headline="Unscored headline",
            source="google_news_rss",
            published_at=datetime(2026, 12, 9, 4, 30),
            sentiment_score=None,
        )
    )
    db.commit()

    assert load_sentiment_dates(db, "RELIANCE.NS") == [(date(2026, 12, 9), 0.0)]


def test_load_prices_as_df_is_sorted_and_empty_without_rows(db):
    assert load_prices_as_df(db, "RELIANCE.NS").empty

    _add_prices(db, "RELIANCE.NS", STOCK_CLOSES)
    db.commit()

    frame = load_prices_as_df(db, "RELIANCE.NS")

    assert list(frame.columns) == ["date", "close"]
    assert frame["date"].tolist() == TRADING_DAYS
    assert frame["close"].tolist() == STOCK_CLOSES


def test_store_research_metrics_inserts_then_updates(db):
    metrics = [
        {
            "symbol": "RELIANCE.NS",
            "date": date(2026, 12, 7),
            "sentiment_score": 0.4,
            "future_return_1d": 0.01,
            "future_return_3d": None,
            "future_return_7d": None,
            "future_return_30d": None,
            "abnormal_return_1d": 0.005,
            "abnormal_return_7d": None,
        }
    ]

    assert store_research_metrics(db, metrics) == {
        "inserted": 1,
        "skipped": 0,
        "updated": 0,
    }

    metrics[0]["future_return_3d"] = 0.02
    assert store_research_metrics(db, metrics) == {
        "inserted": 0,
        "skipped": 0,
        "updated": 1,
    }

    stored = db.query(ResearchMetric).one()
    assert stored.future_return_3d == pytest.approx(0.02)


def test_build_for_symbol_writes_returns_and_abnormal_returns():
    with get_db() as db:
        _add_news(db, datetime(2026, 12, 7, 4, 30), 0.4, "Headline A")
        _add_prices(db, "RELIANCE.NS", STOCK_CLOSES)
        _add_prices(db, "^NSEI", BENCHMARK_CLOSES)
        db.commit()

    stats = build_for_symbol("RELIANCE.NS")

    assert stats == {
        "symbol": "RELIANCE.NS",
        "sentiment_dates": 1,
        "inserted": 1,
        "skipped": 0,
        "updated": 0,
    }

    with get_db() as db:
        stored = db.query(ResearchMetric).one()

    assert stored.date == date(2026, 12, 7)
    assert stored.sentiment_score == pytest.approx(0.4)
    assert stored.future_return_1d == pytest.approx(0.01)
    assert stored.future_return_3d == pytest.approx(0.05)
    # 1-day benchmark return is flat, so the abnormal return is the stock's.
    assert stored.abnormal_return_1d == pytest.approx(0.01)
    assert stored.future_return_30d is None


def test_build_for_symbol_without_prices_stores_nothing():
    with get_db() as db:
        _add_news(db, datetime(2026, 12, 7, 4, 30), 0.4, "Headline A")
        db.commit()

    stats = build_for_symbol("RELIANCE.NS")

    assert stats["inserted"] == 0
    assert stats["sentiment_dates"] == 1

    with get_db() as db:
        assert db.query(ResearchMetric).count() == 0
