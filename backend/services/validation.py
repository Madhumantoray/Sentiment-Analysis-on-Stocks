"""Symbol validation and normalisation shared by the API and services.

Keeping this in one place stops the API routes, the sentiment service and
the price service from drifting apart on what a valid symbol looks like or
which suffix the database uses as a key.
"""

import re

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.-]{1,20}$")
NSE_SUFFIX = ".NS"


def validate_symbol(symbol: str) -> str:
    """Return the upper-case symbol, or raise ValueError if it is invalid."""
    normalized = (symbol or "").strip().upper()
    if not SYMBOL_PATTERN.fullmatch(normalized):
        raise ValueError("Invalid symbol")
    return normalized


def to_db_symbol(symbol: str) -> str:
    """Return the yfinance-style symbol used as the database key.

    ``RELIANCE`` becomes ``RELIANCE.NS``; ``RELIANCE.NS`` is returned as is.
    """
    normalized = validate_symbol(symbol)
    if normalized.endswith(NSE_SUFFIX):
        return normalized
    return normalized + NSE_SUFFIX
