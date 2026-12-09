"""Tests for the collection scripts' database writes."""

from datetime import date

import pandas as pd
import pytest

from database.models import StockPrice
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
