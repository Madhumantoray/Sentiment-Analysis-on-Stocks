"""End-to-end tests for the FastAPI routes using a temporary database."""

from datetime import date

import pytest

from database.database import get_db
from database.models import NewsSentiment, ResearchMetric, StockPrice


def _add_research_rows(count: int) -> None:
    with get_db() as db:
        for index in range(count):
            db.add(
                ResearchMetric(
                    symbol="RELIANCE.NS",
                    date=date(2026, 12, 1 + index),
                    sentiment_score=0.1 * (index + 1),
                    future_return_1d=0.001 * (index + 1),
                    future_return_7d=0.01 * (index + 1),
                )
            )
        db.commit()


def test_home_reports_the_api_is_running(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"message": "Stock API Running"}
    assert response.headers["X-Content-Type-Options"] == "nosniff"


@pytest.mark.parametrize(
    "path",
    ["/stock/BAD%20SYMBOL", "/news/BAD%20SYMBOL", "/research/metrics/BAD%20SYMBOL"],
)
def test_invalid_symbols_are_rejected(client, path):
    assert client.get(path).json() == {"error": "Invalid symbol"}


def test_stock_route_returns_service_records(client, monkeypatch):
    import main

    monkeypatch.setattr(
        main,
        "get_stock_records",
        lambda **kwargs: [{"Date": "2026-12-09", "Close": 1500.0, "symbol": kwargs["symbol"]}],
    )

    payload = client.get("/stock/RELIANCE?timeframe=1M").json()

    assert payload == [{"Date": "2026-12-09", "Close": 1500.0, "symbol": "RELIANCE"}]


def test_stock_route_turns_validation_errors_into_an_error_body(client, monkeypatch):
    import main

    def _boom(**kwargs):
        raise ValueError("Invalid timeframe")

    monkeypatch.setattr(main, "get_stock_records", _boom)

    assert client.get("/stock/RELIANCE?timeframe=9Y").json() == {
        "error": "Invalid timeframe"
    }


def test_sentiment_route_passes_records_through(client, monkeypatch):
    import main

    monkeypatch.setattr(
        main,
        "get_sentiment_records",
        lambda symbol: [{"date": "2026-12-09", "avg_sentiment": 0.2, "article_count": 3}],
    )

    payload = client.get("/sentiment/reliance").json()

    assert payload == [{"date": "2026-12-09", "avg_sentiment": 0.2, "article_count": 3}]


def test_news_route_returns_stored_headlines(client):
    from datetime import datetime

    with get_db() as db:
        db.add(
            NewsSentiment(
                symbol="RELIANCE.NS",
                headline="Reliance Q2 profit rises",
                source="google_news_rss",
                published_at=datetime(2026, 12, 9, 4, 30),
                sentiment_label="positive",
                sentiment_confidence=0.91,
                sentiment_score=0.91,
            )
        )
        db.commit()

    payload = client.get("/news/reliance").json()

    assert len(payload) == 1
    assert payload[0]["headline"] == "Reliance Q2 profit rises"
    assert payload[0]["sentiment_label"] == "positive"


def test_research_metrics_route_reports_when_nothing_is_stored(client):
    payload = client.get("/research/metrics/RELIANCE").json()

    assert payload == {"error": "No research metrics found for RELIANCE.NS"}


def test_research_metrics_route_returns_rows_in_date_order(client):
    _add_research_rows(3)

    payload = client.get("/research/metrics/RELIANCE").json()

    assert [row["date"] for row in payload] == [
        "2026-12-01",
        "2026-12-02",
        "2026-12-03",
    ]
    assert payload[0]["sentiment_score"] == pytest.approx(0.1)
    assert payload[0]["future_return_7d"] == pytest.approx(0.01)


def test_correlation_route_needs_enough_observations(client):
    _add_research_rows(2)

    assert client.get("/research/correlation").json() == {
        "error": "Insufficient data for correlation analysis"
    }


def test_correlation_route_summarises_a_larger_sample(client):
    _add_research_rows(6)

    payload = client.get("/research/correlation").json()

    assert payload["n"] == 6
    assert payload["pearson"]["r"] == pytest.approx(1.0)
    assert "spearman" in payload


def test_pipeline_status_counts_every_table(client):
    _add_research_rows(2)
    with get_db() as db:
        db.add(
            StockPrice(
                symbol="RELIANCE.NS",
                date=date(2026, 12, 9),
                close=1500.0,
            )
        )
        db.commit()

    payload = client.get("/research/pipeline/status").json()

    assert payload["research_metrics"]["total_records"] == 2
    assert payload["stock_prices"] == {
        "total_records": 1,
        "symbols": ["RELIANCE.NS"],
    }
    assert payload["news_sentiment"]["total_records"] == 0
