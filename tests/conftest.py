"""Shared pytest fixtures. All tests run on CPU with the synthetic Sinhala corpus."""

from __future__ import annotations

import importlib.util

import pytest

from sfm import fixtures

HAS_TORCH = importlib.util.find_spec("torch") is not None


def pytest_collection_modifyitems(config, items):
    if HAS_TORCH:
        return
    skip = pytest.mark.skip(reason="torch not installed")
    for item in items:
        if "torch" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def corpus() -> list[dict]:
    """The labelled synthetic corpus (see sfm/fixtures.py)."""
    return fixtures.make_corpus(n_clean=60, seed=0)


@pytest.fixture()
def corpus_path(tmp_path, corpus):
    return fixtures.write_jsonl(tmp_path / "fixture.jsonl", corpus)
