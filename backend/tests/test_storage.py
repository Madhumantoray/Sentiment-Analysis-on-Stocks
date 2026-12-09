"""Tests for the collection scripts' database writes."""

from datetime import date, datetime

import pandas as pd
import pytest

from database.models import NewsSentiment, StockPrice
from scripts.collect_news import parse_published_at, store_scored_articles
from scripts.collect_stock_data import store_prices


def _price_frame(**overrides) -> pd.DataFrame:
    row = {
        "date": date(2026, 12, 9),
        "open": 1500.0,
        "high": 1520.0,
        "low": 1490.0,
        "close": 1510.0,
        "volume": 123456,
        "rsi": 55.5,
        "macd": 1.2,
        "macd_signal": 0.9,
        "macd_histogram": 0.3,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_store_prices_writes_a_row(db):
    stats = store_prices("RELIANCE.NS", _price_frame())

    assert stats == {"inserted": 1, "skipped": 0}

    stored = db.query(StockPrice).one()
    assert stored.symbol == "RELIANCE.NS"
    assert stored.close == pytest.approx(1510.0)
    assert stored.volume == 123456


def test_store_prices_keeps_missing_values_null(db):
    frame = _price_frame(open=float("nan"), rsi=float("nan"), volume=float("nan"))

    store_prices("RELIANCE.NS", frame)

    stored = db.query(StockPrice).one()
    assert stored.open is None
    assert stored.rsi is None
    assert stored.volume is None
    assert stored.close == pytest.approx(1510.0)


def test_store_prices_skips_a_duplicate_symbol_and_date(db):
    frame = _price_frame()

    first = store_prices("RELIANCE.NS", frame)
    second = store_prices("RELIANCE.NS", frame)

    assert first == {"inserted": 1, "skipped": 0}
    assert second == {"inserted": 0, "skipped": 1}
    assert db.query(StockPrice).count() == 1


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2026-12-09T10:00:00Z", datetime(2026, 12, 9, 10, 0)),
        ("2026-12-09T15:30:00+05:30", datetime(2026, 12, 9, 10, 0)),
        ("2026-12-09T10:00:00", datetime(2026, 12, 9, 10, 0)),
        (datetime(2026, 12, 9, 10, 0), datetime(2026, 12, 9, 10, 0)),
        ("not-a-date", None),
        (None, None),
    ],
)
def test_parse_published_at_normalises_to_naive_utc(raw, expected):
    assert parse_published_at(raw) == expected


def test_store_scored_articles_skips_duplicates_and_bad_dates(db):
    articles = [
        {"headline": "Reliance Q2 profit rises", "published_date": "2026-12-09T10:00:00Z"},
        {"headline": "Reliance Q2 profit rises", "published_date": "2026-12-09T10:00:00Z"},
        {"headline": "Undated headline", "published_date": "not-a-date"},
    ]
    scored = [
        {"label": "positive", "confidence": 0.9, "sentiment_score": 0.9},
        {"label": "positive", "confidence": 0.9, "sentiment_score": 0.9},
        {"label": "neutral", "confidence": 0.5, "sentiment_score": 0.0},
    ]

    stats = store_scored_articles(db, "RELIANCE.NS", articles, scored)

    assert stats == {"inserted": 1, "skipped": 2}

    stored = db.query(NewsSentiment).one()
    assert stored.headline == "Reliance Q2 profit rises"
    assert stored.published_at == datetime(2026, 12, 9, 10, 0)
    assert stored.sentiment_label == "positive"
