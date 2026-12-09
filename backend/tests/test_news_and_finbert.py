"""Tests for RSS date parsing and the FinBERT scoring wrapper."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services.finbert_service import analyze_sentiment
from services.news_service import parse_entry_date


def test_parse_entry_date_prefers_published_over_updated():
    entry = SimpleNamespace(
        published="Wed, 09 Dec 2026 04:30:00 GMT",
        updated="Thu, 10 Dec 2026 04:30:00 GMT",
    )

    assert parse_entry_date(entry) == datetime(2026, 12, 9, 4, 30, tzinfo=timezone.utc)


def test_parse_entry_date_falls_back_to_updated_and_converts_to_utc():
    entry = SimpleNamespace(updated="Wed, 09 Dec 2026 10:00:00 +0530")

    assert parse_entry_date(entry) == datetime(2026, 12, 9, 4, 30, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "entry", [SimpleNamespace(), SimpleNamespace(published="not a date")]
)
def test_parse_entry_date_returns_none_when_unusable(entry):
    assert parse_entry_date(entry) is None


@pytest.fixture
def fake_classifier(monkeypatch):
    predictions = [
        {"label": "positive", "score": 0.82},
        {"label": "negative", "score": 0.61},
        {"label": "neutral", "score": 0.99},
    ]
    seen = {}

    def classify(headlines, truncation=True):
        seen["headlines"] = headlines
        seen["truncation"] = truncation
        return predictions

    monkeypatch.setattr("services.finbert_service.get_finbert_pipeline", lambda: classify)
    return seen


def test_analyze_sentiment_maps_labels_to_signed_scores(fake_classifier):
    articles = [
        {"headline": "Profit rises", "published_date": "2026-12-09T04:30:00+00:00"},
        {"headline": "Profit falls", "published_date": "2026-12-09T05:30:00+00:00"},
        {"headline": "Board meeting held", "published_date": "2026-12-09T06:30:00+00:00"},
    ]

    scored = analyze_sentiment(articles)

    assert fake_classifier["headlines"] == [a["headline"] for a in articles]
    assert fake_classifier["truncation"] is True
    assert [row["label"] for row in scored] == ["positive", "negative", "neutral"]
    assert scored[0]["sentiment_score"] == pytest.approx(0.82)
    assert scored[1]["sentiment_score"] == pytest.approx(-0.61)
    assert scored[2]["sentiment_score"] == 0.0
    assert scored[0]["published_date"] == "2026-12-09T04:30:00+00:00"


def test_analyze_sentiment_returns_nothing_for_no_articles():
    assert analyze_sentiment([]) == []
