"""Tests for headline cleaning and daily sentiment aggregation."""

from services.aggregation_service import aggregate_daily_sentiment, to_ist_date
from services.cleaning_service import clean_articles, clean_headline


def test_clean_headline_strips_source_suffix_and_unescapes_html():
    assert clean_headline("Reliance Q2 profit rises - Moneycontrol") == (
        "Reliance Q2 profit rises"
    )
    assert clean_headline("Infosys &amp; TCS win deals") == "Infosys & TCS win deals"


def test_clean_articles_drops_empty_headlines():
    articles = [
        {"headline": "TCS wins deal - Moneycontrol", "published_date": "2026-12-09"},
        {"headline": " - Moneycontrol", "published_date": "2026-12-09"},
    ]

    cleaned = clean_articles(articles)

    assert cleaned == [{"headline": "TCS wins deal", "published_date": "2026-12-09"}]


def test_aggregate_returns_empty_list_for_no_articles():
    assert aggregate_daily_sentiment([]) == []


def test_aggregate_groups_headlines_from_the_same_day():
    # 04:00 UTC and 16:00 UTC are both 9 Dec in IST.
    articles = [
        {"headline": "A", "published_date": "2026-12-09T04:00:00+00:00", "sentiment_score": 0.5},
        {"headline": "B", "published_date": "2026-12-09T16:00:00+00:00", "sentiment_score": -0.1},
    ]

    daily = aggregate_daily_sentiment(articles)

    assert len(daily) == 1
    assert daily[0]["date"] == "2026-12-09"
    assert daily[0]["article_count"] == 2
    assert daily[0]["avg_sentiment"] == 0.2


def test_aggregate_uses_the_ist_calendar_date():
    # 20:00 UTC on 9 Dec is 01:30 IST on 10 Dec.
    articles = [
        {"headline": "A", "published_date": "2026-12-09T20:00:00+00:00", "sentiment_score": 0.4},
    ]

    assert aggregate_daily_sentiment(articles)[0]["date"] == "2026-12-10"


def test_aggregate_rolls_seven_days_and_sorts_by_date():
    articles = [
        {"headline": "day3", "published_date": "2026-12-11T04:00:00+00:00", "sentiment_score": 0.3},
        {"headline": "day1", "published_date": "2026-12-09T04:00:00+00:00", "sentiment_score": 0.1},
        {"headline": "day2", "published_date": "2026-12-10T04:00:00+00:00", "sentiment_score": 0.2},
    ]

    daily = aggregate_daily_sentiment(articles)

    assert [row["date"] for row in daily] == [
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
    ]
    assert [row["rolling_sentiment"] for row in daily] == [0.1, 0.15, 0.2]


def test_aggregate_skips_rows_without_a_date_or_score():
    articles = [
        {"headline": "no date", "sentiment_score": 0.5},
        {"headline": "bad date", "published_date": "not-a-date", "sentiment_score": 0.5},
        {"headline": "no score", "published_date": "2026-12-09T04:00:00+00:00"},
        {"headline": "good", "published_date": "2026-12-09T04:00:00+00:00", "sentiment_score": 0.5},
    ]

    daily = aggregate_daily_sentiment(articles)

    assert len(daily) == 1
    assert daily[0]["article_count"] == 1


def test_to_ist_date_accepts_strings_dates_and_datetimes():
    from datetime import date, datetime, timezone

    assert to_ist_date("2026-12-09") == date(2026, 12, 9)
    assert to_ist_date("2026-12-09T04:00:00Z") == date(2026, 12, 9)
    assert to_ist_date(datetime(2026, 12, 9, 4, 0, tzinfo=timezone.utc)) == date(2026, 12, 9)
    assert to_ist_date(None) is None
