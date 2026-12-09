"""Tests for price frame preparation, validation and indicators."""

import math

import pandas as pd
import pytest

from services.stock_data import (
    add_indicators,
    normalize_nse_symbol,
    prepare_price_frame,
    validate_inputs,
)


def _price_frame(rows: int = 40) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="D", name="Date")
    closes = [100.0 + 5 * math.sin(index) for index in range(rows)]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1000] * rows,
        },
        index=index,
    )


def test_symbol_is_normalised_to_the_nse_ticker():
    assert normalize_nse_symbol("reliance") == "RELIANCE.NS"
    assert normalize_nse_symbol("RELIANCE.NS") == "RELIANCE.NS"


@pytest.mark.parametrize(
    "symbol,timeframe,start,end",
    [
        ("RELIANCE; DROP TABLE", "1Y", None, None),
        ("RELIANCE", "2Y", None, None),
        ("RELIANCE", "1Y", "2026-13-01", None),
        ("RELIANCE", "1Y", "2026-12-31", "2026-01-01"),
    ],
)
def test_validate_inputs_rejects_bad_requests(symbol, timeframe, start, end):
    with pytest.raises(ValueError):
        validate_inputs(symbol=symbol, timeframe=timeframe, start=start, end=end)


def test_validate_inputs_accepts_a_normal_request():
    validate_inputs(symbol="RELIANCE", timeframe="1Y", start="2026-01-01", end="2026-12-01")


def test_prepare_price_frame_flattens_multiindex_columns():
    index = pd.date_range("2026-12-07", periods=2, freq="D", name="Date")
    frame = pd.DataFrame(
        {"Close": [100.0, 101.0], "Volume": [10, 20]},
        index=index,
    )
    frame.columns = pd.MultiIndex.from_product(
        [["Close", "Volume"], ["RELIANCE.NS"]]
    )

    prepared = prepare_price_frame(frame)

    assert list(prepared.columns) == ["Date", "Close", "Volume"]
    assert prepared["Date"].iloc[0].date().isoformat() == "2026-12-07"


def test_add_indicators_leaves_the_warmup_rows_empty():
    records = add_indicators(_price_frame()).to_dict(orient="records")

    assert records[0]["RSI"] is None
    assert records[-1]["RSI"] is not None
    assert 0 < records[-1]["RSI"] < 100
    assert records[-1]["MACD"] is not None
    assert records[-1]["MACD_SIGNAL"] is not None
    assert records[-1]["MACD_DIFF"] == pytest.approx(
        records[-1]["MACD"] - records[-1]["MACD_SIGNAL"]
    )
