"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_data_env(monkeypatch):
    """Tests must not read the real data or results folders from the shell environment."""
    monkeypatch.delenv("ISIC_DATA_ROOT", raising=False)
    monkeypatch.delenv("RESULTS_ROOT", raising=False)
