"""Shared fixtures for the backend test suite.

``database/database.py`` reads ``STOCK_DB_URL`` at import time, so the
environment has to point at a throwaway SQLite file before any backend
module is imported.  Each test then starts from empty tables.
"""

import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_TMP_DIR = tempfile.mkdtemp(prefix="stockresearch-tests-")
os.environ["STOCK_DB_URL"] = f"sqlite:///{Path(_TMP_DIR) / 'test.db'}"

import pytest  # noqa: E402  (must come after the environment is set)

from database.database import Base, engine  # noqa: E402


@pytest.fixture(autouse=True)
def empty_tables():
    """Give every test a database with the tables created and no rows."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture
def db():
    from database.database import get_db

    with get_db() as session:
        yield session


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as test_client:
        yield test_client
