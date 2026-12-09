"""Daily aggregation of FinBERT-scored headlines.

Headlines arrive with a full publication timestamp, so grouping on the raw
value would produce one "day" per article.  Rows are grouped by the
publication's calendar date in IST (the exchange timezone) instead, and
``article_count`` records how many headlines fed that day's average.
"""

from datetime import date, datetime, timedelta, timezone

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
ROLLING_WINDOW_DAYS = 7


def parse_published_date(value):
    """Parse a published_date value into a datetime, or None if unparseable."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass

    try:
        return datetime.fromisoformat(text[:10])
    except ValueError:
        return None


def to_ist_date(value):
    """Return the IST calendar date of a published_date value, or None."""
    moment = parse_published_date(value)
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(IST).date()


def aggregate_daily_sentiment(scored_articles):
    """Average FinBERT scores per IST calendar day.

    Returns a list of dicts with ``date``, ``avg_sentiment``,
    ``rolling_sentiment`` (mean of the last 7 observed days) and
    ``article_count``, sorted by date ascending.
    """
    if not scored_articles:
        return []

    rows = []
    for article in scored_articles:
        day = to_ist_date(article.get("published_date"))
        score = article.get("sentiment_score")

        if day is None or score is None:
            continue

        rows.append({"date": day, "sentiment_score": float(score)})

    if not rows:
        return []

    df = pd.DataFrame(rows)
    grouped = (
        df.groupby("date", as_index=False)
        .agg(
            avg_sentiment=("sentiment_score", "mean"),
            article_count=("sentiment_score", "count"),
        )
        .sort_values("date")
    )

    grouped["rolling_sentiment"] = (
        grouped["avg_sentiment"].rolling(window=ROLLING_WINDOW_DAYS, min_periods=1).mean()
    )
    grouped["avg_sentiment"] = grouped["avg_sentiment"].round(4)
    grouped["rolling_sentiment"] = grouped["rolling_sentiment"].round(4)

    return [
        {
            "date": row["date"].isoformat(),
            "avg_sentiment": float(row["avg_sentiment"]),
            "rolling_sentiment": float(row["rolling_sentiment"]),
            "article_count": int(row["article_count"]),
        }
        for row in grouped.to_dict(orient="records")
    ]
