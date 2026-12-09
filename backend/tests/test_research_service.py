"""Tests for forward and abnormal return computation."""

from datetime import date

import pandas as pd

from services.research_service import (
    build_research_metrics,
    compute_abnormal_returns,
    compute_future_returns,
)

DATES = [
    date(2026, 12, 7),
    date(2026, 12, 8),
    date(2026, 12, 9),
    date(2026, 12, 10),
    date(2026, 12, 11),
]
CLOSES = [100.0, 101.0, 99.0, 105.0, 110.0]


def _prices(closes=CLOSES):
    return pd.DataFrame({"date": DATES, "close": closes})


def test_future_returns_use_later_closes_only():
    returns = compute_future_returns(date(2026, 12, 7), _prices())

    assert returns["future_return_1d"] == round((101.0 - 100.0) / 100.0, 6)
    assert returns["future_return_3d"] == round((105.0 - 100.0) / 100.0, 6)
    # Windows that extend past the available prices stay empty.
    assert returns["future_return_7d"] is None
    assert returns["future_return_30d"] is None


def test_future_returns_are_null_when_the_date_has_no_price():
    returns = compute_future_returns(date(2026, 12, 12), _prices())

    assert set(returns.values()) == {None}


def test_future_returns_are_null_when_the_close_is_zero():
    returns = compute_future_returns(date(2026, 12, 7), _prices([0.0, 1.0, 2.0, 3.0, 4.0]))

    assert set(returns.values()) == {None}


def test_abnormal_return_is_the_difference_from_the_benchmark():
    stock = compute_future_returns(date(2026, 12, 7), _prices())
    benchmark = compute_future_returns(
        date(2026, 12, 7), _prices([200.0, 200.0, 200.0, 202.0, 204.0])
    )

    abnormal = compute_abnormal_returns(stock, benchmark)

    assert abnormal["abnormal_return_1d"] == round(stock["future_return_1d"] - 0.0, 6)
    assert abnormal["abnormal_return_7d"] is None


def test_build_research_metrics_keeps_one_row_per_sentiment_date():
    metrics = build_research_metrics(
        symbol="RELIANCE.NS",
        sentiment_dates=[(date(2026, 12, 7), 0.42), (date(2026, 12, 9), -0.1)],
        stock_prices_df=_prices(),
        benchmark_prices_df=_prices([200.0, 201.0, 202.0, 203.0, 204.0]),
    )

    assert len(metrics) == 2
    assert metrics[0]["symbol"] == "RELIANCE.NS"
    assert metrics[0]["sentiment_score"] == 0.42
    assert metrics[0]["future_return_1d"] is not None
    assert metrics[1]["date"] == date(2026, 12, 9)
