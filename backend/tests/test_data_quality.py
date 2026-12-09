"""Tests for the trading calendar, timezone and dedup helpers."""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from services.data_quality import (
    IST,
    align_to_market_hours,
    deduplicate_headlines,
    get_next_trading_day,
    get_trading_day_offset,
    handle_missing_prices,
    is_trading_day,
    normalize_to_ist,
)


def test_weekends_and_holidays_are_not_trading_days():
    assert is_trading_day(date(2026, 12, 9)) is True      # Wednesday
    assert is_trading_day(date(2026, 12, 12)) is False    # Saturday
    assert is_trading_day(date(2026, 12, 13)) is False    # Sunday
    assert is_trading_day(date(2026, 12, 25)) is False    # NSE holiday


def test_next_trading_day_skips_the_christmas_break():
    assert get_next_trading_day(date(2026, 12, 9)) == date(2026, 12, 9)
    assert get_next_trading_day(date(2026, 12, 25)) == date(2026, 12, 28)


def test_trading_day_offset_counts_trading_days_only():
    assert get_trading_day_offset(date(2026, 12, 24), 0) == date(2026, 12, 24)
    assert get_trading_day_offset(date(2026, 12, 24), 1) == date(2026, 12, 28)
    assert get_trading_day_offset(date(2026, 12, 7), 2) == date(2026, 12, 9)


def test_trading_day_offset_rejects_negative_offsets():
    with pytest.raises(ValueError):
        get_trading_day_offset(date(2026, 12, 9), -1)


def test_normalize_to_ist_treats_naive_datetimes_as_utc():
    normalized = normalize_to_ist(datetime(2026, 12, 9, 10, 0))
    assert normalized == datetime(2026, 12, 9, 15, 30, tzinfo=IST)

    aware = normalize_to_ist(datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc))
    assert aware == normalized


def test_news_before_close_stays_on_the_same_day():
    published = datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc)  # 14:30 IST
    assert align_to_market_hours(published) == date(2026, 12, 9)


def test_news_after_close_moves_to_the_next_trading_day():
    published = datetime(2026, 12, 9, 10, 30, tzinfo=timezone.utc)  # 16:00 IST
    assert align_to_market_hours(published) == date(2026, 12, 10)

    friday_close = datetime(2026, 12, 11, 11, 0, tzinfo=timezone.utc)  # 16:30 IST
    assert align_to_market_hours(friday_close) == date(2026, 12, 14)


def test_weekend_news_moves_to_monday():
    published = datetime(2026, 12, 12, 6, 0, tzinfo=timezone.utc)  # Saturday
    assert align_to_market_hours(published) == date(2026, 12, 14)


def test_deduplicate_headlines_keeps_first_occurrence():
    articles = [
        {"headline": "Reliance Q2 profit rises - Moneycontrol"},
        {"headline": "Reliance  Q2 profit rises  - Moneycontrol"},
        {"headline": "TCS wins deal"},
    ]

    unique = deduplicate_headlines(articles)

    assert [a["headline"] for a in unique] == [
        "Reliance Q2 profit rises - Moneycontrol",
        "TCS wins deal",
    ]


def test_handle_missing_prices_forward_fills_and_drops():
    frame = pd.DataFrame(
        {
            "date": [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)],
            "close": [100.0, None, 102.0],
        }
    )

    filled = handle_missing_prices(frame.copy(), strategy="forward_fill")
    assert filled["close"].tolist() == [100.0, 100.0, 102.0]

    dropped = handle_missing_prices(frame.copy(), strategy="drop")
    assert dropped["close"].tolist() == [100.0, 102.0]

    with pytest.raises(ValueError):
        handle_missing_prices(frame.copy(), strategy="nonsense")
