"""Tests use synthetic inputs and never load a local model by default."""

import pytest


@pytest.fixture(autouse=True)
def isolate_encoder(monkeypatch):
    monkeypatch.delenv("PA_HARNESS_ENCODER_DIR", raising=False)
